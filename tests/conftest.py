import pytest

from triage.catalog import load_catalog
from triage.vectorstore import build_index


@pytest.fixture(scope="session")
def catalog():
    return load_catalog()


@pytest.fixture(scope="session")
def index_dir(tmp_path_factory, catalog):
    """Build a throwaway index so tests never touch data/chroma/."""
    path = tmp_path_factory.mktemp("chroma")
    build_index(catalog, chroma_dir=path)
    return path
