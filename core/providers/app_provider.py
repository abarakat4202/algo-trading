from data.interfaces import IDataPipelineOrchestrator
from data.orchestrator import DataPipelineOrchestrator
from ..provider import ServiceProvider

class AppServiceProvider(ServiceProvider):
    def register(self) -> None:
        pass
    
    def boot(self):
        self.register_data_pipeline_services()
        orchestrator = DataPipelineOrchestrator(
                    self.app.config,
                    self.get_data_loader(),
                    self.get_preprocessor(),
                    self.get_feature_engineer(),
                    self.get_target_creator(),
                    self.get_normalizer()
                )
                
        self.app.instance(IDataPipelineOrchestrator, orchestrator)
        self.app.instance(DataPipelineOrchestrator, orchestrator)

    def register_data_pipeline_services(self) -> None:
        """
        Register all data pipeline services with automatic config injection.
        
        Services registered:
        - IDataLoader -> DataLoader
        - IDataPreprocessor -> DataPreprocessor
        - IFeatureEngineer -> FeatureEngineer
        - ITargetCreator -> TargetCreator
        - IDataNormalizer -> DataNormalizer
        """
        from data.interfaces import (IDataLoader, IDataPreprocessor, IFeatureEngineer, 
                                     ITargetCreator, IDataNormalizer)
        from data.loaders import DataLoader
        from data.preprocessors import DataPreprocessor
        from data.features import FeatureEngineer
        from data.targets import TargetCreator
        from data.normalizers import DataNormalizer
        
        # Register DataLoader with config injection
        self.app.bind(
            IDataLoader,
            lambda **args: DataLoader(args.get('config', self.app.config))
        )
        
        # Register DataPreprocessor with config injection
        self.app.bind(
            IDataPreprocessor,
            lambda **args: DataPreprocessor(args.get('config', self.app.config))
        )
        
        # Register FeatureEngineer with config injection
        self.app.bind(
            IFeatureEngineer,
            lambda **args: FeatureEngineer(args.get('config', self.app.config))
        )
        
        # # Register TargetCreator with config injection
        self.app.bind(
            ITargetCreator,
            lambda **args: TargetCreator(args.get('config', self.app.config))
        )
        
        # # Register DataNormalizer with config injection
        self.app.bind(
            IDataNormalizer,
            lambda **args: DataNormalizer(args.get('config', self.app.config))
        )
        
        self.app.logger.info("✅ Data pipeline services registered")
    
    def get_data_loader(self):
        """Get IDataLoader instance."""
        from data.interfaces import IDataLoader
        return self.app.resolve(IDataLoader)
    
    def get_preprocessor(self):
        """Get IDataPreprocessor instance."""
        from data.interfaces import IDataPreprocessor
        return self.app.resolve(IDataPreprocessor)
    
    def get_feature_engineer(self):
        """Get IFeatureEngineer instance."""
        from data.interfaces import IFeatureEngineer
        return self.app.resolve(IFeatureEngineer)
    
    def get_target_creator(self):
        """Get ITargetCreator instance."""
        from data.interfaces import ITargetCreator
        return self.app.resolve(ITargetCreator)
    
    def get_normalizer(self):
        """Get IDataNormalizer instance."""
        from data.interfaces import IDataNormalizer
        return self.app.resolve(IDataNormalizer)

    def get_data_pipeline_orchestrator(self):
        """Get DataPipelineOrchestrator instance."""
        from data.interfaces import IDataPipelineOrchestrator
        return self.app.resolve(IDataPipelineOrchestrator)