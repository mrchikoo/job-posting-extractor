from datetime import date

import pytest

from jobex.pipeline import Extractor

TODAY = date(2026, 11, 15)


@pytest.fixture(scope="session")
def rules_only():
    return Extractor(use_ner=False, llm=None)


@pytest.fixture(scope="session")
def hybrid():
    return Extractor(use_ner=True, llm=None)
