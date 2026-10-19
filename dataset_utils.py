"""Language filtering for scoped OWSM training runs."""
from typing import Iterable, Optional, Set

INDIAN_ENG_LANGUAGE_CODES: Set[str] = {
    "eng",
    "hin",
    "ben",
    "mar",
    "tel",
    "tam",
    "kan",
    "mal",
    "guj",
}

# Regional dataset paths are single-language; used when no language column exists.
_PATH_LANGUAGE_HINTS = (
    ("telugu", "tel"),
    ("tamil", "tam"),
    ("kannada", "kan"),
    ("malayalam", "mal"),
    ("gujarati", "guj"),
)


def infer_dataset_language(dataset_path: str) -> Optional[str]:
    path_lower = dataset_path.lower()
    for fragment, lang in _PATH_LANGUAGE_HINTS:
        if fragment in path_lower:
            return lang
    return None


def filter_dataset_languages(dataset, allowed: Iterable[str], dataset_path: str = ""):
    """Keep rows whose language is in allowed; regional paths without a column pass through."""
    allowed_set = set(allowed)
    inferred = infer_dataset_language(dataset_path)

    if "language" not in dataset.column_names:
        if inferred and inferred in allowed_set:
            return dataset
        if inferred and inferred not in allowed_set:
            return dataset.select([])
        return dataset

    indices = [i for i, lang in enumerate(dataset["language"]) if lang in allowed_set]
    return dataset.select(indices)


def maybe_filter_dataset(dataset, language_filter: Optional[Iterable[str]], dataset_path: str = ""):
    if not language_filter:
        return dataset
    return filter_dataset_languages(dataset, language_filter, dataset_path)
