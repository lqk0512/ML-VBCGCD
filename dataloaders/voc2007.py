from utils.dataloader import StrictPerClassIncrementalLoader


class VOC2007Loader:
    """Adapter for MaskCut region vectors in VOC2007.

    The extractor writes a legacy-compatible subdirectory containing only regions
    with a weak XML-matched label. Unmatched regions remain in the master files and
    metadata, but are excluded from the original VB-CGCD loader because its session
    scheduler requires an integer class ID for every training sample.
    """
    def __init__(self, args):
        self.args = args

    def _make(self):
        loader = StrictPerClassIncrementalLoader(
            data_dir=self.args.data_dir,
            pretrained_model_name=self.args.pretrained_model_name,
            base=self.args.base,
            increment=self.args.increment,
            num_labeled=self.args.num_labeled,
            num_novel_inc=self.args.num_novel_inc,
            num_known_inc=self.args.num_known_inc,
        )
        train_loader = loader.train_dataloader()
        test_all_loader = loader.test_dataloader(mode="all")
        test_novel_loader = loader.test_dataloader(mode="novel")
        test_old_loader = loader.test_dataloader(mode="old")
        return train_loader, test_novel_loader, test_old_loader, test_all_loader

    def makeT5Loader(self):
        return self._make()

    def makeT10Loader(self):
        return self._make()

    def makeVinLoader(self):
        return self._make()
