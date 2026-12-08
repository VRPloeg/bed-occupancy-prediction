from pathlib import Path


def get_project_root() -> Path:
    """Returns the project root folder as a Path object."""
    return Path(__file__).parent.parent.parent.parent


PATH_INPUTS = get_project_root() / "inputs"
PATH_OUTPUTS = get_project_root() / "outputs"
PATH_IMAGES = get_project_root() / "images"
