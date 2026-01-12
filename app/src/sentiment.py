"""Local lexicon based sentiment/emotion analysis with negation handling."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, Tuple
import re

# Importar as negações do parser
from .nlp_parser import NEGATIONS

# Estrutura: "palavra": (Polaridade, Subjetividade, Emoção)
# Polaridade: -1.0 (Negativo) a 1.0 (Positivo)
BASE_LEXICON: Dict[str, Tuple[float, float, str]] = {
    # --- ALEGRIA (JOY) ---
    "feliz": (0.9, 0.7, "alegria"), "contente": (0.8, 0.6, "alegria"),
    "excelente": (0.9, 0.6, "alegria"), "bom": (0.6, 0.5, "alegria"),
    "adoro": (0.9, 0.8, "alegria"), "amo": (1.0, 0.9, "alegria"),
    "fantástico": (0.9, 0.8, "alegria"), "maravilhoso": (1.0, 0.9, "alegria"),
    "happy": (0.9, 0.7, "alegria"), "great": (0.8, 0.6, "alegria"),
    "love": (0.9, 0.8, "alegria"), "good": (0.6, 0.5, "alegria"),
    "amazing": (0.9, 0.8, "alegria"), "fun": (0.8, 0.6, "alegria"),
    "ganhei": (0.9, 0.5, "alegria"), "win": (0.9, 0.5, "alegria"),
    "parabéns": (0.9, 0.6, "alegria"), "congrats": (0.9, 0.6, "alegria"),
    "top": (0.7, 0.6, "alegria"), "fixe": (0.7, 0.6, "alegria"),
    "legal": (0.6, 0.5, "alegria"), "espetáculo": (0.9, 0.8, "alegria"),
    "brutal": (0.8, 0.7, "alegria"), "lindo": (0.8, 0.7, "alegria"),
    "obrigado": (0.5, 0.2, "alegria"), "thanks": (0.5, 0.2, "alegria"),
    "excited": (0.8, 0.7, "alegria"), "entusiasmado": (0.8, 0.7, "alegria"),
    "orgulho": (0.9, 0.7, "alegria"), "proud": (0.9, 0.7, "alegria"),
    "rir": (0.7, 0.5, "alegria"), "laugh": (0.7, 0.5, "alegria"),
    "lol": (0.6, 0.4, "alegria"), "haha": (0.6, 0.4, "alegria"),

    # --- TRISTEZA (SADNESS) ---
    "infelizmente": (-0.7, 0.8, "tristeza"), "triste": (-0.9, 0.9, "tristeza"),
    "magoado": (-0.8, 0.8, "tristeza"), "deprimido": (-0.9, 0.9, "tristeza"),
    "pena": (-0.5, 0.6, "tristeza"), "chumbar": (-0.8, 0.5, "tristeza"),
    "sad": (-0.8, 0.8, "tristeza"), "bad": (-0.7, 0.6, "tristeza"),
    "sorry": (-0.5, 0.5, "tristeza"), "miss": (-0.6, 0.7, "tristeza"),
    "cry": (-0.8, 0.8, "tristeza"), "chorar": (-0.8, 0.8, "tristeza"),
    "alone": (-0.7, 0.8, "tristeza"), "sozinho": (-0.7, 0.8, "tristeza"),
    "perdi": (-0.8, 0.6, "tristeza"), "lost": (-0.8, 0.6, "tristeza"),
    "saudade": (-0.6, 0.8, "tristeza"), "luto": (-1.0, 0.9, "tristeza"),
    "desiludido": (-0.7, 0.7, "tristeza"), "disappointed": (-0.7, 0.7, "tristeza"),
    "cansei": (-0.6, 0.6, "tristeza"), "tired": (-0.5, 0.5, "tristeza"),
    "pobre": (-0.4, 0.2, "tristeza"), "poor": (-0.4, 0.2, "tristeza"),

    # --- RAIVA (ANGER) ---
    "raiva": (-0.9, 0.8, "raiva"), "furioso": (-0.9, 0.8, "raiva"),
    "irritado": (-0.7, 0.8, "raiva"), "chato": (-0.6, 0.7, "raiva"),
    "odeio": (-1.0, 0.9, "raiva"), "detesto": (-0.9, 0.9, "raiva"),
    "estúpido": (-0.8, 0.9, "raiva"), "horrível": (-0.9, 0.8, "raiva"),
    "anger": (-0.9, 0.8, "raiva"), "hate": (-0.9, 0.9, "raiva"),
    "annoying": (-0.7, 0.7, "raiva"), "terrible": (-0.9, 0.8, "raiva"),
    "mad": (-0.8, 0.8, "raiva"), "lento": (-0.5, 0.4, "raiva"),
    "burro": (-0.8, 0.9, "raiva"), "idiot": (-0.8, 0.9, "raiva"),
    "merda": (-0.9, 0.9, "raiva"), "shit": (-0.9, 0.9, "raiva"),
    "porra": (-0.8, 0.9, "raiva"), "fuck": (-0.9, 0.9, "raiva"),
    "injusto": (-0.7, 0.6, "raiva"), "unfair": (-0.7, 0.6, "raiva"),
    "farto": (-0.7, 0.7, "raiva"), "fed up": (-0.7, 0.7, "raiva"),

    # --- MEDO (FEAR) ---
    "medo": (-0.8, 0.8, "medo"), "assustado": (-0.7, 0.8, "medo"),
    "perigoso": (-0.7, 0.4, "medo"), "nervoso": (-0.5, 0.7, "medo"),
    "ansioso": (-0.5, 0.8, "medo"), "pânico": (-0.9, 0.9, "medo"),
    "scared": (-0.8, 0.8, "medo"), "afraid": (-0.7, 0.8, "medo"),
    "fear": (-0.8, 0.8, "medo"), "danger": (-0.8, 0.5, "medo"),
    "horror": (-0.9, 0.9, "medo"), "socorro": (-0.5, 0.6, "medo"),
    "help": (-0.4, 0.6, "medo"), "correr": (-0.2, 0.4, "medo"),
    "fugir": (-0.5, 0.6, "medo"), "run": (-0.2, 0.4, "medo"),
    "stress": (-0.6, 0.5, "medo"), "tenso": (-0.5, 0.5, "medo"),

    # --- SURPRESA (SURPRISE) ---
    "surpresa": (0.3, 0.6, "surpresa"), "espantado": (0.4, 0.7, "surpresa"),
    "choque": (-0.2, 0.8, "surpresa"), "incrivel": (0.8, 0.7, "surpresa"),
    "wow": (0.5, 0.6, "surpresa"), "surprise": (0.3, 0.6, "surpresa"),
    "shocked": (-0.2, 0.8, "surpresa"), "really?": (0.1, 0.5, "surpresa"),
    "sério?": (0.1, 0.5, "surpresa"), "nossa": (0.3, 0.6, "surpresa"),
    "eita": (0.1, 0.5, "surpresa"), "omg": (0.2, 0.6, "surpresa"),
    "impossível": (-0.1, 0.4, "surpresa"), "impossible": (-0.1, 0.4, "surpresa"),

    # --- NOJO (DISGUST) ---
    "nojo": (-0.9, 0.9, "nojo"), "nojento": (-0.9, 0.9, "nojo"),
    "podre": (-0.9, 0.6, "nojo"), "lixo": (-0.8, 0.8, "nojo"),
    "enjoo": (-0.6, 0.8, "nojo"), "repugnante": (-0.9, 0.8, "nojo"),
    "disgust": (-0.9, 0.9, "nojo"), "gross": (-0.8, 0.8, "nojo"),
    "trash": (-0.8, 0.8, "nojo"), "sick": (-0.7, 0.8, "nojo"),
    "ew": (-0.6, 0.9, "nojo"), "nasty": (-0.8, 0.8, "nojo"),
    "vomitar": (-0.9, 0.9, "nojo"), "cheiro": (-0.3, 0.4, "nojo"), # contexto negativo usual

    # --- CONFIANÇA (TRUST) ---
    "confio": (0.8, 0.7, "confiança"), "verdade": (0.6, 0.2, "confiança"),
    "certo": (0.5, 0.3, "confiança"), "seguro": (0.7, 0.4, "confiança"),
    "amigo": (0.8, 0.6, "confiança"), "concordo": (0.6, 0.4, "confiança"),
    "trust": (0.8, 0.7, "confiança"), "true": (0.6, 0.2, "confiança"),
    "sure": (0.6, 0.3, "confiança"), "safe": (0.7, 0.4, "confiança"),
    "agree": (0.6, 0.4, "confiança"), "friend": (0.8, 0.6, "confiança"),
    "claro": (0.4, 0.2, "confiança"), "definitely": (0.5, 0.3, "confiança"),
    "líder": (0.5, 0.3, "confiança"), "apoio": (0.7, 0.5, "confiança"),

    # --- ANTECIPAÇÃO (ANTICIPATION) ---
    "espero": (0.4, 0.6, "antecipação"), "breve": (0.2, 0.2, "antecipação"),
    "ansiosamente": (0.6, 0.8, "antecipação"), "preparado": (0.5, 0.4, "antecipação"),
    "hope": (0.6, 0.6, "antecipação"), "wait": (0.0, 0.5, "antecipação"),
    "soon": (0.3, 0.2, "antecipação"), "ready": (0.5, 0.4, "antecipação"),
    "plan": (0.2, 0.1, "antecipação"), "plano": (0.2, 0.1, "antecipação"),
    "amanhã": (0.1, 0.1, "antecipação"), "tomorrow": (0.1, 0.1, "antecipação"),
    "vamos": (0.3, 0.3, "antecipação"), "let's": (0.3, 0.3, "antecipação"),
    "futuro": (0.4, 0.2, "antecipação"), "future": (0.4, 0.2, "antecipação"),
}

EMOTION_PRIORITY = ["raiva", "nojo", "medo", "tristeza", "alegria", "surpresa", "antecipação", "confiança"]

# Frases chave de calibração (sobrepõem a análise lexical)
# Estrutura: frase -> (polaridade, subjetividade, emoção)
PHRASE_CALIBRATION: Dict[str, Tuple[float, float, str]] = {
    "estou muito feliz": (0.95, 0.85, "alegria"),
    "estou feliz": (0.9, 0.8, "alegria"),
    "estou triste": (-0.9, 0.9, "tristeza"),
    "estou com medo": (-0.85, 0.85, "medo"),
    "estou com raiva": (-1.0, 0.9, "raiva"),
    "estou chateado": (-0.7, 0.8, "raiva"),
    "estou confiante": (0.7, 0.7, "confiança"),
    "estou ansioso": (-0.5, 0.8, "medo"),
    # EN frases chave
    "i am happy": (0.9, 0.8, "alegria"),
    "i am sad": (-0.9, 0.9, "tristeza"),
    "i am angry": (-1.0, 0.9, "raiva"),
    "i am afraid": (-0.85, 0.85, "medo"),
    "i am confident": (0.7, 0.7, "confiança"),
    "i feel anxious": (-0.5, 0.8, "medo"),
}

SENTILEX_PATH = Path(__file__).resolve().parent.parent / "data" / "SentiLex-PT02" / "SentiLex-flex-PT02.txt"
SENTILEX_POL_RE = re.compile(r"POL:[^=]*=([-]?\d)")

class SentimentAnalyzer:
    """Aggregates lexicon scores (PT/EN) with SentiLex + VADER and negation handling."""

    def __init__(self) -> None:
        self.lexicon = dict(BASE_LEXICON)
        self.lexicon.update(self._load_sentilex())
        self.vader = self._init_vader()

    def analyze(self, text: str, tokens: list[str]) -> tuple[float, float, str]:
        # Frases calibradas têm prioridade e produzem scores consistentes
        calibration = self._match_calibration(text, tokens)
        if calibration:
            return calibration

        if not tokens:
            tokens = []
            
        total_polarity = 0.0
        total_subjectivity = 0.0
        lex_hits = 0
        emotions = Counter()
        
        for i, token in enumerate(tokens):
            token_lower = token.lower()
            
            entry = self.lexicon.get(token_lower)
            if not entry:
                continue
                
            polarity, subjectivity, emotion = entry
            
            # --- LÓGICA DE NEGAÇÃO ---
            if self._is_negated(tokens, i):
                polarity = polarity * -1.0
                if emotion == "alegria": emotion = "tristeza"
                elif emotion == "tristeza": emotion = "alegria"
                elif emotion == "raiva": emotion = "calmo"
                elif emotion == "medo": emotion = "confiança"
                elif emotion == "confiança": emotion = "medo"
                elif emotion == "nojo": emotion = "neutro"
                elif emotion == "antecipação": emotion = "surpresa"
            # -------------------------

            total_polarity += polarity
            total_subjectivity += subjectivity
            lex_hits += 1
            emotions[emotion] += 1

        if lex_hits:
            polarity_score = total_polarity / lex_hits
            subjectivity_score = total_subjectivity / lex_hits
            final_emotion = self._select_emotion(emotions)
        else:
            polarity_score = 0.0
            subjectivity_score = 0.1
            final_emotion = "neutro"

        # VADER (EN) complementa o léxico PT/EN
        vader_scores = self._vader_scores(text or " ".join(tokens))
        if vader_scores:
            compound = vader_scores.get("compound", 0.0)
            vader_subjectivity = 1.0 - vader_scores.get("neu", 0.0)

            if lex_hits:
                polarity_score = (polarity_score + compound) / 2
                subjectivity_score = min(1.0, (subjectivity_score + vader_subjectivity) / 2)
                if final_emotion == "neutro":
                    if compound > 0.1:
                        final_emotion = "alegria"
                    elif compound < -0.1:
                        final_emotion = "tristeza"
            else:
                polarity_score = compound
                subjectivity_score = vader_subjectivity
                if compound > 0.1:
                    final_emotion = "alegria"
                elif compound < -0.1:
                    final_emotion = "tristeza"
                else:
                    final_emotion = "neutro"
        
        return polarity_score, subjectivity_score, final_emotion

    @staticmethod
    def _select_emotion(counter: Counter) -> str:
        if not counter:
            return "neutro"
        best_emotion = "neutro"
        best_count = 0
        for emotion in EMOTION_PRIORITY:
            count = counter.get(emotion, 0)
            if count > best_count:
                best_count = count
                best_emotion = emotion
        if best_count > 0:
            return best_emotion
        return counter.most_common(1)[0][0]

    @staticmethod
    def _is_negated(tokens: list[str], idx: int) -> bool:
        """Considera janela curta para capturar 'não é bom', 'não estou feliz'."""
        start = max(0, idx - 3)
        window = tokens[start:idx]
        return any(t.lower() in NEGATIONS for t in window)

    def _load_sentilex(self) -> Dict[str, Tuple[float, float, str]]:
        """Lê SentiLex (PT-PT) e converte para polaridade/subjetividade/emocao."""
        if not SENTILEX_PATH.exists():
            return {}
        entries: Dict[str, Tuple[float, float, str]] = {}
        try:
            with SENTILEX_PATH.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "," not in line:
                        continue
                    surface, rest = line.split(",", 1)
                    m = SENTILEX_POL_RE.search(rest)
                    if not m:
                        continue
                    pol_int = int(m.group(1))
                    pol_int = max(-1, min(1, pol_int))
                    polarity = float(pol_int)
                    subjectivity = 0.7 if pol_int != 0 else 0.3
                    if pol_int > 0:
                        emotion = "alegria"
                    elif pol_int < 0:
                        emotion = "tristeza"
                    else:
                        emotion = "neutro"
                    entries[surface.lower()] = (polarity, subjectivity, emotion)
        except Exception:
            # Falha silenciosa para não quebrar a app se o ficheiro estiver ausente/corrompido
            return {}
        return entries

    def _init_vader(self):
        """Inicializa VADER (NLTK). Se faltar o lexicon, devolve None."""
        try:
            from nltk.sentiment import SentimentIntensityAnalyzer
            return SentimentIntensityAnalyzer()
        except Exception:
            # Pode falhar se o resource não estiver disponível; sugerir download via README
            return None

    def _vader_scores(self, text: str) -> Dict[str, float] | None:
        if not self.vader:
            return None
        try:
            return self.vader.polarity_scores(text or "")
        except Exception:
            return None

    @staticmethod
    def _match_calibration(text: str, tokens: list[str]) -> Tuple[float, float, str] | None:
        """
        Verifica se a frase contém algum padrão calibrado (PT/EN).
        Útil para frases-chave ditas pelos utilizadores.
        """
        haystack = (text or "").lower()
        if not haystack:
            haystack = " ".join(tokens).lower()

        for phrase, result in PHRASE_CALIBRATION.items():
            if phrase in haystack:
                return result
        return None

__all__ = ["SentimentAnalyzer"]
