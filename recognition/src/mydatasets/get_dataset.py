from .mine_multi import MINE_MULTI


def get_dataset(data_root, dataset_name, **kwargs):
    if dataset_name == "mine_multi":
        return MINE_MULTI(data_root, **kwargs)
    else:
        raise NotImplementedError