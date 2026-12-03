from . import datagrabber
from . import markers

from junifer.pipeline import PipelineComponentRegistry
from junifer.utils import logger


def _add_dependency() -> None:
    """Add juni-farm to the dependencies of its components.

    junifer stores the versions of the dependencies in the metadata of the
    features, and they are part of their hash: the features computed with
    another version of juni-farm have another MD5.

    """
    registry = PipelineComponentRegistry()
    for step in registry.steps:
        for name in registry.step_components(step):
            klass = registry.get_class(step, name)
            if klass.__module__.split(".")[0] != __name__:
                continue
            dependencies = getattr(klass, "_DEPENDENCIES", None) or set()
            if isinstance(dependencies, str):
                dependencies = {dependencies}
            klass._DEPENDENCIES = {*dependencies, "juni-farm"}


_add_dependency()

logger.info("Juni-Farm is ready!")
