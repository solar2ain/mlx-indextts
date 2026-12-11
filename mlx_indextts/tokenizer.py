"""Tokenizer for IndexTTS using SentencePiece BPE."""

from pathlib import Path
from typing import List, Optional, Union

import sentencepiece as spm

from mlx_indextts.normalize import TextNormalizer, tokenize_by_cjk_char
from mlx_indextts.text_segmentation import boundary_priority


class TextTokenizer:
    """Text tokenizer for IndexTTS using SentencePiece BPE.

    Handles text tokenization with support for CJK characters.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        normalizer: Optional[TextNormalizer] = None,
    ):
        """Initialize tokenizer.

        Args:
            model_path: Path to SentencePiece model file
            normalizer: Optional text normalizer
        """
        self.model_path = Path(model_path)
        self.normalizer = normalizer or TextNormalizer()

        # Load SentencePiece model
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(self.model_path))

        # Vocabulary info
        self.vocab_size = self.sp.GetPieceSize()

    def normalize(self, text: str) -> str:
        """Normalize text before tokenization."""
        return self.normalizer.normalize(text)

    def tokenize(self, text: str, normalize: bool = True) -> List[str]:
        """Tokenize text into subword tokens.

        Args:
            text: Input text
            normalize: Whether to normalize text first

        Returns:
            List of token strings
        """
        if normalize:
            text = self.normalize(text)

        # Add spaces around CJK characters
        text = tokenize_by_cjk_char(text)

        # Tokenize with SentencePiece
        tokens = self.sp.EncodeAsPieces(text)

        return tokens

    def encode(self, text: str, normalize: bool = True) -> List[int]:
        """Encode text to token IDs.

        Args:
            text: Input text
            normalize: Whether to normalize text first

        Returns:
            List of token IDs
        """
        if normalize:
            text = self.normalize(text)

        # Add spaces around CJK characters
        text = tokenize_by_cjk_char(text)

        # Encode with SentencePiece
        ids = self.sp.EncodeAsIds(text)

        return ids

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs to text.

        Args:
            ids: List of token IDs

        Returns:
            Decoded text
        """
        return self.sp.DecodeIds(ids)

    def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
        """Convert token strings to IDs.

        Args:
            tokens: List of token strings

        Returns:
            List of token IDs
        """
        return [self.sp.PieceToId(token) for token in tokens]

    def convert_ids_to_tokens(self, ids: List[int]) -> List[str]:
        """Convert token IDs to strings.

        Args:
            ids: List of token IDs

        Returns:
            List of token strings
        """
        return [self.sp.IdToPiece(id) for id in ids]

    def split_segments(
        self,
        tokens: List[str],
        max_tokens_per_segment: int = 120,
    ) -> List[List[str]]:
        """Pack sentences within the token limit before falling back to clauses."""
        if max_tokens_per_segment < 1:
            raise ValueError("max_tokens_per_segment must be positive")
        segments: list[list[str]] = []
        start = 0
        while start < len(tokens):
            limit = min(start + max_tokens_per_segment, len(tokens))
            end = limit
            if limit < len(tokens):
                boundaries = [limit, 0, 0, 0]
                for offset in range(start + 1, limit + 1):
                    tail = "".join(tokens[max(start, offset - 3):offset]).replace("▁", "")
                    following = tokens[offset].lstrip("▁")
                    rank = boundary_priority(tail, following)
                    if rank:
                        boundaries[rank] = offset
                end = next(index for index in reversed(boundaries) if index)
            segments.append(tokens[start:end])
            start = end
        return segments
