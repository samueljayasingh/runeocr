from .base import _CharacterGenerator, _WordGenerator

__all__ = ["CharacterGenerator", "WordGenerator"]


class CharacterGenerator(_CharacterGenerator):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)


class WordGenerator(_WordGenerator):
    pass
