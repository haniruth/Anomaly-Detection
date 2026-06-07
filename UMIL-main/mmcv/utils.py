class Registry:
    def __init__(self, name):
        self.name = name
        self.module_dict = {}

    def register_module(self, module=None, name=None):
        def _register(cls):
            module_name = name or cls.__name__
            self.module_dict[module_name] = cls
            return cls

        if module is not None:
            return _register(module)
        return _register

    def get(self, key):
        return self.module_dict.get(key)


def build_from_cfg(cfg, registry, default_args=None):
    if not isinstance(cfg, dict):
        raise TypeError("cfg must be a dict")
    if "type" not in cfg:
        raise KeyError("cfg must contain the key 'type'")

    args = cfg.copy()
    obj_type = args.pop("type")
    if default_args:
        for key, value in default_args.items():
            args.setdefault(key, value)

    if isinstance(obj_type, str):
        obj_cls = registry.get(obj_type)
        if obj_cls is None:
            raise KeyError("{} is not registered in {}".format(obj_type, registry.name))
    else:
        obj_cls = obj_type
    return obj_cls(**args)
