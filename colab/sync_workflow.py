#!/usr/bin/env python3
"""
Git-based Synchronization Workflow for Local-Colab Development
=============================================================

This script provides automated synchronization between local development
and Google Colab environments, enabling seamless CI/CD workflows.

Features:
- Automatic Git push/pull synchronization
- Change detection and selective sync
- Conflict resolution
- Backup and rollback capabilities
- Integration with GitHub Actions

Usage:
    python sync_workflow.py --mode push --message "Updated model config"
    python sync_workflow.py --mode pull --auto-merge
    python sync_workflow.py --mode status
"""

import os
import sys
import subprocess
import argparse
import json
import yaml
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import logging
from datetime import datetime
import hashlib

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GitSyncManager:
    """Manages Git-based synchronization between local and Colab environments."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.repo_path = Path(config.get('repo_path', '.'))
        self.branch = config.get('branch', 'main')
        self.remote = config.get('remote', 'origin')
        self.auto_merge = config.get('auto_merge', False)
        self.backup_enabled = config.get('backup_enabled', True)
        self.sync_interval = config.get('sync_interval', 300)  # 5 minutes
        
        # Setup paths
        self.backup_dir = self.repo_path / '.sync_backups'
        self.sync_log = self.repo_path / '.sync_log.json'
        self.sync_state = self.repo_path / '.sync_state.json'
        
        # Initialize
        self._init_sync_state()
        
    def _init_sync_state(self):
        """Initialize synchronization state tracking."""
        if not self.sync_state.exists():
            self.sync_state.write_text(json.dumps({
                'last_sync': None,
                'last_commit': None,
                'conflicts': [],
                'backups': []
            }))
            
    def _get_sync_state(self) -> Dict[str, Any]:
        """Get current synchronization state."""
        if self.sync_state.exists():
            return json.loads(self.sync_state.read_text())
        return {}
        
    def _update_sync_state(self, state: Dict[str, Any]):
        """Update synchronization state."""
        self.sync_state.write_text(json.dumps(state, indent=2))
        
    def _log_sync_operation(self, operation: str, details: Dict[str, Any]):
        """Log synchronization operation."""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'details': details
        }
        
        # Load existing log
        if self.sync_log.exists():
            log_data = json.loads(self.sync_log.read_text())
        else:
            log_data = {'operations': []}
            
        # Add new entry
        log_data['operations'].append(log_entry)
        
        # Keep only last 100 entries
        if len(log_data['operations']) > 100:
            log_data['operations'] = log_data['operations'][-100:]
            
        # Save log
        self.sync_log.write_text(json.dumps(log_data, indent=2))
        
    def _run_git_command(self, command: str, check: bool = True) -> Tuple[bool, str, str]:
        """Run a Git command and return success, stdout, stderr."""
        try:
            result = subprocess.run(
                command, 
                shell=True, 
                check=check,
                capture_output=True, 
                text=True,
                cwd=self.repo_path
            )
            return True, result.stdout, result.stderr
        except subprocess.CalledProcessError as e:
            return False, e.stdout, e.stderr
            
    def _get_file_hash(self, file_path: Path) -> str:
        """Get SHA256 hash of a file."""
        if not file_path.exists():
            return ""
        return hashlib.sha256(file_path.read_bytes()).hexdigest()
        
    def _get_changed_files(self) -> List[Path]:
        """Get list of changed files since last sync."""
        # Get files changed in last commit
        success, stdout, stderr = self._run_git_command(
            f"git diff --name-only HEAD~1 HEAD"
        )
        
        if not success:
            logger.warning(f"Failed to get changed files: {stderr}")
            return []
            
        changed_files = []
        for line in stdout.strip().split('\n'):
            if line.strip():
                file_path = self.repo_path / line.strip()
                if file_path.exists():
                    changed_files.append(file_path)
                    
        return changed_files
        
    def _create_backup(self, files: List[Path]) -> str:
        """Create backup of specified files."""
        if not self.backup_enabled:
            return ""
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = self.backup_dir / timestamp
        backup_dir.mkdir(parents=True, exist_ok=True)
        
        backed_up_files = []
        for file_path in files:
            if file_path.exists():
                # Create directory structure in backup
                backup_file = backup_dir / file_path.relative_to(self.repo_path)
                backup_file.parent.mkdir(parents=True, exist_ok=True)
                
                # Copy file
                import shutil
                shutil.copy2(file_path, backup_file)
                backed_up_files.append(str(backup_file.relative_to(self.repo_path)))
                
        # Save backup metadata
        backup_metadata = {
            'timestamp': timestamp,
            'files': backed_up_files,
            'commit_hash': self._get_current_commit_hash()
        }
        
        metadata_file = backup_dir / 'metadata.json'
        metadata_file.write_text(json.dumps(backup_metadata, indent=2))
        
        logger.info(f"✅ Backup created: {backup_dir}")
        return timestamp
        
    def _get_current_commit_hash(self) -> str:
        """Get current commit hash."""
        success, stdout, stderr = self._run_git_command("git rev-parse HEAD")
        if success:
            return stdout.strip()
        return ""
        
    def _get_remote_commit_hash(self) -> str:
        """Get remote commit hash."""
        success, stdout, stderr = self._run_git_command(
            f"git ls-remote {self.remote} {self.branch}"
        )
        if success and stdout:
            return stdout.split()[0]
        return ""
        
    def _has_conflicts(self) -> bool:
        """Check if there are merge conflicts."""
        success, stdout, stderr = self._run_git_command("git status --porcelain")
        if success:
            return "UU" in stdout or "AA" in stdout or "DD" in stdout
        return False
        
    def _resolve_conflicts(self, strategy: str = "ours") -> bool:
        """Resolve merge conflicts."""
        if not self._has_conflicts():
            return True
            
        logger.info(f"🔧 Resolving conflicts using strategy: {strategy}")
        
        if strategy == "ours":
            # Keep local changes
            success, stdout, stderr = self._run_git_command("git checkout --ours .")
            if success:
                self._run_git_command("git add .")
                return True
        elif strategy == "theirs":
            # Keep remote changes
            success, stdout, stderr = self._run_git_command("git checkout --theirs .")
            if success:
                self._run_git_command("git add .")
                return True
        elif strategy == "manual":
            # Let user resolve manually
            logger.info("⚠️ Manual conflict resolution required")
            return False
            
        return False
        
    def push_changes(self, message: str = "Auto-sync from local") -> bool:
        """Push local changes to remote repository."""
        logger.info("📤 Pushing changes to remote...")
        
        # Check if there are changes to commit
        success, stdout, stderr = self._run_git_command("git status --porcelain")
        if not success or not stdout.strip():
            logger.info("ℹ️ No changes to push")
            return True
            
        # Get changed files for backup
        changed_files = self._get_changed_files()
        if changed_files:
            backup_id = self._create_backup(changed_files)
        else:
            backup_id = ""
            
        # Add all changes
        success, stdout, stderr = self._run_git_command("git add .")
        if not success:
            logger.error(f"Failed to add changes: {stderr}")
            return False
            
        # Commit changes
        success, stdout, stderr = self._run_git_command(f'git commit -m "{message}"')
        if not success:
            logger.error(f"Failed to commit changes: {stderr}")
            return False
            
        # Push to remote
        success, stdout, stderr = self._run_git_command(f"git push {self.remote} {self.branch}")
        if not success:
            logger.error(f"Failed to push changes: {stderr}")
            return False
            
        # Update sync state
        state = self._get_sync_state()
        state['last_sync'] = datetime.now().isoformat()
        state['last_commit'] = self._get_current_commit_hash()
        if backup_id:
            state['backups'].append(backup_id)
        self._update_sync_state(state)
        
        # Log operation
        self._log_sync_operation('push', {
            'message': message,
            'commit_hash': self._get_current_commit_hash(),
            'backup_id': backup_id,
            'changed_files': [str(f.relative_to(self.repo_path)) for f in changed_files]
        })
        
        logger.info("✅ Changes pushed successfully")
        return True
        
    def pull_changes(self, auto_merge: bool = None) -> bool:
        """Pull changes from remote repository."""
        logger.info("📥 Pulling changes from remote...")
        
        if auto_merge is None:
            auto_merge = self.auto_merge
            
        # Fetch latest changes
        success, stdout, stderr = self._run_git_command(f"git fetch {self.remote}")
        if not success:
            logger.error(f"Failed to fetch changes: {stderr}")
            return False
            
        # Check if there are local changes
        success, stdout, stderr = self._run_git_command("git status --porcelain")
        has_local_changes = success and stdout.strip()
        
        if has_local_changes:
            if auto_merge:
                # Stash local changes
                success, stdout, stderr = self._run_git_command("git stash")
                if not success:
                    logger.error(f"Failed to stash changes: {stderr}")
                    return False
                    
        # Pull changes
        success, stdout, stderr = self._run_git_command(f"git pull {self.remote} {self.branch}")
        if not success:
            logger.error(f"Failed to pull changes: {stderr}")
            return False
            
        # Check for conflicts
        if self._has_conflicts():
            if auto_merge:
                if not self._resolve_conflicts("ours"):
                    logger.error("Failed to resolve conflicts automatically")
                    return False
            else:
                logger.error("Merge conflicts detected. Manual resolution required.")
                return False
                
        # Restore stashed changes if any
        if has_local_changes and auto_merge:
            success, stdout, stderr = self._run_git_command("git stash pop")
            if not success:
                logger.warning(f"Failed to restore stashed changes: {stderr}")
                
        # Update sync state
        state = self._get_sync_state()
        state['last_sync'] = datetime.now().isoformat()
        state['last_commit'] = self._get_current_commit_hash()
        self._update_sync_state(state)
        
        # Log operation
        self._log_sync_operation('pull', {
            'commit_hash': self._get_current_commit_hash(),
            'auto_merge': auto_merge,
            'had_local_changes': has_local_changes
        })
        
        logger.info("✅ Changes pulled successfully")
        return True
        
    def get_sync_status(self) -> Dict[str, Any]:
        """Get synchronization status."""
        logger.info("📊 Checking synchronization status...")
        
        # Get current state
        state = self._get_sync_state()
        
        # Get commit hashes
        local_commit = self._get_current_commit_hash()
        remote_commit = self._get_remote_commit_hash()
        
        # Check for local changes
        success, stdout, stderr = self._run_git_command("git status --porcelain")
        has_local_changes = success and stdout.strip()
        
        # Check if behind/ahead
        success, stdout, stderr = self._run_git_command("git status -sb")
        status_info = stdout.strip() if success else ""
        
        # Get recent commits
        success, stdout, stderr = self._run_git_command("git log --oneline -5")
        recent_commits = stdout.strip().split('\n') if success else []
        
        status = {
            'local_commit': local_commit,
            'remote_commit': remote_commit,
            'has_local_changes': bool(has_local_changes),
            'status_info': status_info,
            'recent_commits': recent_commits,
            'last_sync': state.get('last_sync'),
            'conflicts': state.get('conflicts', []),
            'backups': state.get('backups', [])
        }
        
        return status
        
    def auto_sync(self) -> bool:
        """Perform automatic synchronization based on configuration."""
        logger.info("🔄 Performing automatic synchronization...")
        
        status = self.get_sync_status()
        
        # Check if we need to pull
        if status['local_commit'] != status['remote_commit']:
            logger.info("📥 Remote has new changes, pulling...")
            if not self.pull_changes():
                return False
                
        # Check if we need to push
        if status['has_local_changes']:
            logger.info("📤 Local has changes, pushing...")
            if not self.push_changes("Auto-sync from local"):
                return False
                
        logger.info("✅ Auto-sync complete")
        return True
        
    def cleanup_backups(self, keep_count: int = 10):
        """Clean up old backups."""
        if not self.backup_dir.exists():
            return
            
        backups = sorted(self.backup_dir.iterdir(), key=lambda x: x.name, reverse=True)
        
        if len(backups) > keep_count:
            for backup in backups[keep_count:]:
                import shutil
                shutil.rmtree(backup)
                logger.info(f"🗑️ Removed old backup: {backup.name}")
                
    def print_status(self):
        """Print detailed synchronization status."""
        status = self.get_sync_status()
        
        print("\n" + "="*60)
        print("📊 SYNCHRONIZATION STATUS")
        print("="*60)
        
        print(f"📁 Repository: {self.repo_path}")
        print(f"🌿 Branch: {self.branch}")
        print(f"🔗 Remote: {self.remote}")
        
        print(f"\n📋 Commit Status:")
        print(f"  Local:  {status['local_commit'][:8]}...")
        print(f"  Remote: {status['remote_commit'][:8]}...")
        
        if status['local_commit'] == status['remote_commit']:
            print("  ✅ In sync")
        else:
            print("  ⚠️ Out of sync")
            
        print(f"\n📝 Local Changes:")
        if status['has_local_changes']:
            print("  ⚠️ Has uncommitted changes")
        else:
            print("  ✅ No uncommitted changes")
            
        print(f"\n🕒 Last Sync: {status['last_sync'] or 'Never'}")
        
        if status['recent_commits']:
            print(f"\n📜 Recent Commits:")
            for commit in status['recent_commits'][:3]:
                print(f"  {commit}")
                
        if status['backups']:
            print(f"\n💾 Backups: {len(status['backups'])} available")
            
        print("="*60)


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description="Git-based synchronization workflow")
    parser.add_argument("--mode", choices=["push", "pull", "status", "auto"], 
                       default="status", help="Synchronization mode")
    parser.add_argument("--message", default="Auto-sync", 
                       help="Commit message for push operations")
    parser.add_argument("--auto-merge", action="store_true", 
                       help="Enable automatic conflict resolution")
    parser.add_argument("--config", help="Path to configuration file")
    parser.add_argument("--repo-path", default=".", 
                       help="Path to Git repository")
    parser.add_argument("--branch", default="main", 
                       help="Git branch to use")
    parser.add_argument("--remote", default="origin", 
                       help="Git remote to use")
    
    args = parser.parse_args()
    
    # Load configuration
    config = {
        'repo_path': args.repo_path,
        'branch': args.branch,
        'remote': args.remote,
        'auto_merge': args.auto_merge,
        'backup_enabled': True,
        'sync_interval': 300
    }
    
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            user_config = yaml.safe_load(f)
            config.update(user_config)
    
    # Initialize sync manager
    sync_manager = GitSyncManager(config)
    
    try:
        if args.mode == "push":
            success = sync_manager.push_changes(args.message)
        elif args.mode == "pull":
            success = sync_manager.pull_changes(args.auto_merge)
        elif args.mode == "status":
            sync_manager.print_status()
            success = True
        elif args.mode == "auto":
            success = sync_manager.auto_sync()
        else:
            logger.error(f"Unknown mode: {args.mode}")
            success = False
            
        if not success:
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Synchronization failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

