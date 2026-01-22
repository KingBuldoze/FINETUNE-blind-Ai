"""
Text Preprocessing and Normalization for Voice-Transcribed Commands

This module handles noisy ASR output by normalizing text, removing filler words,
correcting common ASR errors, and preparing text for NLU processing.
"""

import re
from typing import List, Dict, Tuple
import unicodedata


class TextPreprocessor:
    """
    Preprocessor for voice-transcribed text with ASR error handling.
    
    Handles:
    - Filler word removal (um, uh, like, you know)
    - Punctuation normalization
    - Contraction expansion
    - Common ASR error correction
    - Accent and dialect normalization
    """
    
    # Filler words commonly found in speech
    FILLER_WORDS = {
        'um', 'uh', 'umm', 'uhh', 'er', 'ah', 'like', 'you know',
        'i mean', 'sort of', 'kind of', 'basically', 'actually',
        'literally', 'well', 'so', 'okay', 'ok'
    }
    
    # Common contractions and their expansions
    CONTRACTIONS = {
        "what's": "what is",
        "that's": "that is",
        "there's": "there is",
        "here's": "here is",
        "it's": "it is",
        "he's": "he is",
        "she's": "she is",
        "who's": "who is",
        "where's": "where is",
        "how's": "how is",
        "i'm": "i am",
        "you're": "you are",
        "we're": "we are",
        "they're": "they are",
        "i've": "i have",
        "you've": "you have",
        "we've": "we have",
        "they've": "they have",
        "i'll": "i will",
        "you'll": "you will",
        "he'll": "he will",
        "she'll": "she will",
        "we'll": "we will",
        "they'll": "they will",
        "i'd": "i would",
        "you'd": "you would",
        "he'd": "he would",
        "she'd": "she would",
        "we'd": "we would",
        "they'd": "they would",
        "can't": "cannot",
        "won't": "will not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "hasn't": "has not",
        "haven't": "have not",
        "hadn't": "had not",
        "wouldn't": "would not",
        "shouldn't": "should not",
        "couldn't": "could not",
        "mightn't": "might not",
        "mustn't": "must not",
    }
    
    # Common ASR errors and corrections (context-independent)
    ASR_CORRECTIONS = {
        "reed": "read",
        "red": "read",
        "rede": "read",
        "col": "call",
        "kol": "call",
        "coll": "call",
        "ad": "add",
        "adds": "add",
        "fase": "face",
        "faze": "face",
        "objekt": "object",
        "detekt": "detect",
        "tex": "text",
        "tekst": "text",
        "skreen": "screen",
        "screan": "screen",
        "dokument": "document",
        "kontakt": "contact",
    }
    
    def __init__(self, remove_fillers: bool = True, expand_contractions: bool = True):
        """
        Initialize preprocessor.
        
        Args:
            remove_fillers: Whether to remove filler words
            expand_contractions: Whether to expand contractions
        """
        self.remove_fillers = remove_fillers
        self.expand_contractions = expand_contractions
    
    def normalize_unicode(self, text: str) -> str:
        """Normalize unicode characters to ASCII equivalents"""
        # Normalize to NFKD form and encode to ASCII
        text = unicodedata.normalize('NFKD', text)
        text = text.encode('ascii', 'ignore').decode('ascii')
        return text
    
    def lowercase_and_strip(self, text: str) -> str:
        """Convert to lowercase and strip whitespace"""
        return text.lower().strip()
    
    def remove_extra_whitespace(self, text: str) -> str:
        """Remove extra whitespace and normalize to single spaces"""
        return re.sub(r'\s+', ' ', text).strip()
    
    def expand_contractions_in_text(self, text: str) -> str:
        """Expand contractions to full forms"""
        if not self.expand_contractions:
            return text
        
        words = text.split()
        expanded_words = []
        
        for word in words:
            # Remove punctuation for matching
            word_clean = word.strip('.,!?;:')
            word_lower = word_clean.lower()
            
            if word_lower in self.CONTRACTIONS:
                expanded_words.append(self.CONTRACTIONS[word_lower])
            else:
                expanded_words.append(word_clean)
        
        return ' '.join(expanded_words)
    
    def remove_filler_words(self, text: str) -> str:
        """Remove common filler words from speech"""
        if not self.remove_fillers:
            return text
        
        # Handle multi-word fillers first
        for filler in ['you know', 'i mean', 'sort of', 'kind of']:
            text = re.sub(r'\b' + filler + r'\b', '', text, flags=re.IGNORECASE)
        
        # Handle single-word fillers
        words = text.split()
        filtered_words = [w for w in words if w.lower() not in self.FILLER_WORDS]
        
        return ' '.join(filtered_words)
    
    def correct_asr_errors(self, text: str) -> str:
        """Correct common ASR transcription errors"""
        words = text.split()
        corrected_words = []
        
        for word in words:
            word_lower = word.lower()
            if word_lower in self.ASR_CORRECTIONS:
                corrected_words.append(self.ASR_CORRECTIONS[word_lower])
            else:
                corrected_words.append(word)
        
        return ' '.join(corrected_words)
    
    def normalize_punctuation(self, text: str) -> str:
        """Remove or normalize punctuation"""
        # Remove most punctuation but keep apostrophes for contractions
        text = re.sub(r'[^\w\s\']', ' ', text)
        return text
    
    def handle_repeated_chars(self, text: str) -> str:
        """Handle repeated characters (e.g., 'hellooo' -> 'hello')"""
        # Replace 3+ repeated chars with 2 (keeps 'book' but fixes 'heyyy')
        return re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    def preprocess(self, text: str) -> str:
        """
        Apply full preprocessing pipeline to input text.
        
        Args:
            text: Raw voice-transcribed text
            
        Returns:
            Preprocessed and normalized text
        """
        if not text:
            return ""
        
        # Step 1: Unicode normalization
        text = self.normalize_unicode(text)
        
        # Step 2: Lowercase and strip
        text = self.lowercase_and_strip(text)
        
        # Step 3: Handle repeated characters
        text = self.handle_repeated_chars(text)
        
        # Step 4: Normalize punctuation
        text = self.normalize_punctuation(text)
        
        # Step 5: Expand contractions
        text = self.expand_contractions_in_text(text)
        
        # Step 6: Correct common ASR errors
        text = self.correct_asr_errors(text)
        
        # Step 7: Remove filler words
        text = self.remove_filler_words(text)
        
        # Step 8: Remove extra whitespace
        text = self.remove_extra_whitespace(text)
        
        return text
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Preprocess a batch of texts.
        
        Args:
            texts: List of raw texts
            
        Returns:
            List of preprocessed texts
        """
        return [self.preprocess(text) for text in texts]
    
    def get_preprocessing_stats(self, original: str, processed: str) -> Dict[str, any]:
        """
        Get statistics about preprocessing changes.
        
        Args:
            original: Original text
            processed: Preprocessed text
            
        Returns:
            Dictionary with preprocessing statistics
        """
        return {
            'original_length': len(original),
            'processed_length': len(processed),
            'original_words': len(original.split()),
            'processed_words': len(processed.split()),
            'chars_removed': len(original) - len(processed),
            'words_removed': len(original.split()) - len(processed.split()),
        }


# ============================================================================
# Convenience Functions
# ============================================================================

# Global preprocessor instance
_default_preprocessor = TextPreprocessor()


def preprocess_text(text: str) -> str:
    """
    Preprocess text using default settings.
    
    Args:
        text: Raw voice-transcribed text
        
    Returns:
        Preprocessed text
    """
    return _default_preprocessor.preprocess(text)


def preprocess_batch(texts: List[str]) -> List[str]:
    """
    Preprocess batch of texts using default settings.
    
    Args:
        texts: List of raw texts
        
    Returns:
        List of preprocessed texts
    """
    return _default_preprocessor.preprocess_batch(texts)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    
    test_cases = [
        "Um, can you like, read what's on the screen?",
        "Hey, uh, what's in front of me?",
        "Call mom, please",
        "I mean, can you, like, remember this is John?",
        "Reed the tekst on this dokument",
        "Heyyyy, what's thaaaat?",
    ]
    
    print("Text Preprocessing Examples:")
    print("=" * 80)
    
    for text in test_cases:
        processed = preprocessor.preprocess(text)
        stats = preprocessor.get_preprocessing_stats(text, processed)
        
        print(f"\nOriginal:  {text}")
        print(f"Processed: {processed}")
        print(f"Stats: {stats['words_removed']} words removed, {stats['chars_removed']} chars removed")
