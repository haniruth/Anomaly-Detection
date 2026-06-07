class FileClient:
    def __init__(self, backend="disk", **kwargs):
        if backend != "disk":
            raise ValueError("Only disk FileClient backend is supported by the local shim")
        self.backend = backend
        self.kwargs = kwargs

    def get(self, filepath):
        with open(filepath, "rb") as handle:
            return handle.read()
