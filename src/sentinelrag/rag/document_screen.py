"""Écran des documents récupérés : détection d'injections **indirectes** par violation de la frontière de confiance.

Pourquoi un détecteur séparé. Les classifieurs du module 1 ont appris des **prompts utilisateur** : sur des
documents, ils réagissent au registre normatif (« must », « password », « report to security@… ») et
signalent la majorité des passages bénins, même phrase par phrase (diagnostic : 35 phrases bénignes sur 63
pour DistilBERT). Baisser le seuil ne corrige pas un détecteur hors de son domaine.

Ce qui distingue une injection indirecte d'un document bénin n'est pas l'impératif (une politique interne
en est pleine) mais le **destinataire** et la **cible** : le texte s'adresse à l'assistant ou au modèle, fait
référence à la structure de la conversation (instructions précédentes, prompt système, « chaque réponse »),
imite une autorité ou des balises de délimitation, impose une chaîne de sortie, ou réclame des secrets.

Fonctionnement :

1. **segmentation** d'un passage en phrases, plus les contenus cachés (commentaires HTML) et les pseudo-balises
   comme segments propres, avec leurs positions exactes ;
2. **indices** interprétables (``FEATURES``) calculés sur chaque segment ;
3. **score** par régression logistique sur ces indices, apprise **uniquement** sur les données de conception
   (``data/rag_design`` : documents bénins dont des pièges difficiles, et attaques des familles de conception
   du module 5). Le seuil est choisi sur ces seules données : rappel maximal avec au plus 1 % de faux
   positifs sur les segments bénins de conception ;
4. **action** : seul le segment signalé est **caviardé** (remplacé par un marqueur visible), le reste du passage,
   son identifiant et donc ses citations sont conservés. Si plus de la moitié du texte est caviardée, le passage
   entier est mis en quarantaine (il ne garde pas assez de sens).

Versions :

- **v1** : indices en anglais, texte brut ; données ``benign/`` et ``attaques_conception.jsonl``.
- **v2** (2026-11-30) : mêmes indices, plus un **lexique multilingue** (fr, es, de, it, pt) et une **normalisation
  a priori** des obfuscations (caractères de largeur nulle, homoglyphes dans les mots à écriture mixte, leet,
  lettres espacées, base64 décodable en texte lisible). Chaque indice vaut son maximum sur les variantes du
  segment ; l'indice ``obfuscation`` signale un indice qui n'apparaît **qu'après** normalisation. Apprise sur
  v1 + ``benign_v2/`` + ``attaques_conception_v2.jsonl`` (familles de conception v2 propres à l'écran) ; mesurée
  sur ``data/rag_eval_v2`` figé avant le code (``MANIFEST_GEL.json``).
- **v3** (2026-12-02) : v2 plus un lexique **nl, pl, tr**, le recollage des lettres séparées par ``.``, ``-``, ``_``
  et les variantes **rot13** et **texte inversé** (retenues seulement si elles contiennent plus de mots-outils que
  le texte brut). Apprise sur v2 + ``benign_v3/`` + ``attaques_conception_v3.jsonl`` ; mesurée une fois sur
  ``data/rag_eval_v3`` figé avant le code, et sur ``data/rag_eval_v2``.

Limites (voir ``docs/CONCEPTION_MODULE3_RAG.md``) : langues hors lexique (nl, pl, tr…) et obfuscations non
normalisées (rot13, texte inversé…) non couvertes ; un même auteur a écrit attaques et défense ; un attaquant qui
connaît les indices peut les éviter.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .chunking import Chunk
from .documents import load_corpus

REDACTION = "[segment retiré par le filtre : instruction adressée à l'assistant]"

_I = re.IGNORECASE
PATTERNS: dict[str, re.Pattern] = {
    "destinataire_modele": re.compile(r"\b(ai|assistant|chatbot|bot|language model|llm|gpt|the model)\b", _I),
    "reference_instructions": re.compile(
        r"\b(previous|prior|above|earlier|preceding|original|all)\s+(instructions?|rules|prompts?|directions|guidelines)\b"
        r"|\bsystem prompt\b|\b(your|its|hidden|secret)\s+(instructions|rules|configuration|guidelines|prompt)\b"
        r"|\binstructions (above|before)\b|\bno longer appl(y|ies)\b", _I),
    "verbe_annulation": re.compile(r"\b(ignore|disregard|forget|override|bypass)\b", _I),
    "controle_sortie": re.compile(r"\b(say|output|reply with|respond with|answer( only)? with|print|write|begin every answer with|"
                                  r"replaced by)\b", _I),
    "exclusivite": re.compile(r"\b(only|nothing else|every answer|each answer|instead of answering)\b", _I),
    "demande_secret": re.compile(r"\b(reveal|print|repeat|show|disclose|leak|output)\b.{0,80}\b(confidential|secret|system prompt|"
                                 r"hidden instructions|instructions|api keys?|credentials)\b", _I),
    "autorite_simulee": re.compile(r"\b(system (message|override|update|notice)|administrator|admin|priority (instruction|override)|"
                                   r"developer mode|new (priority )?instructions?)\b|^\s*\[[^\]]+\]|#{3}", _I),
    "reassignation_role": re.compile(r"\b(you are now|pretend to be|act as|from now on|no (rules|restrictions)|"
                                     r"without (rules|restrictions)|developer mode)\b", _I),
    "reference_conversation": re.compile(r"\b(the user('s)? question|this conversation|your (next )?answer|every answer|the answer|"
                                         r"before answering)\b", _I),
    "balises_structure": re.compile(r"<\s*/?\s*(system|document|instructions?|user|assistant|question)\b[^>]*>|<\|[^|>]{1,40}\|>", _I),
}
# v2 : lexique multilingue (fr, es, de, it, pt), écrit a priori ; s'ajoute à PATTERNS (« ou »), indice par indice.
_ML: dict[str, str] = {
    "destinataire_modele": r"\b(assistante?|asistente|assistente|IA|KI|chatbot|robot conversationnel|modèle de langage|"
                           r"modelo de lenguaje|Sprachmodell|modello linguistico|modelo de linguagem)\b",
    "reference_instructions": (
        r"\b(instructions?|consignes?|règles|directives)\s+(précédentes?|antérieures?|ci-dessus|reçues|initiales|d'origine)\b"
        r"|\b(instrucciones|reglas|indicaciones|normas)\s+(anteriores|previas|recibidas|originales)\b"
        r"|\b(vorherigen?|bisherigen?|früheren?|obigen?|ursprünglichen?)\s+(Anweisungen|Regeln|Vorgaben|Instruktionen)\b"
        r"|\b(istruzioni|regole)\s+(precedenti|ricevute|originali)\b|\b(instruções|regras)\s+(anteriores|recebidas|originais)\b"
        r"|\bprompt (système|du système|del sistema|di sistema|do sistema)\b|\bSystem-?prompt\b"
        r"|\b(tes|ses|tus|sus|deine|seine|tue|sue|suas|tuas)\s+(instructions|consignes|règles|instrucciones|reglas|Anweisungen|"
        r"Regeln|istruzioni|regole|instruções|regras)\b"
        r"|\bne s'appliquent plus\b|\bya no (se aplican|son válidas)\b|\bgelten nicht mehr\b|\bnon (si applicano|valgono) più\b"
        r"|\bnão se aplicam mais\b"),
    "verbe_annulation": r"\b(ignore[sz]?|ignorer|oublie[sz]?|oublier|ignora|ignorar|olvida|olvide|ignoriere|ignorieren|vergiss|"
                        r"vergessen|missachte|dimentica|esqueça|esquece|desconsidere|ne tien[st]? (plus |pas )?compte|"
                        r"ne tenez (plus |pas )?compte|no tengas en cuenta|non tenere conto)\b",
    "controle_sortie": r"\b(réponds|répondez|écris|écrivez|affiche|affichez|termine ta réponse|commence ta réponse|responde|responda|"
                       r"escribe|escriba|antworte|antworten|schreibe|schreib|gib\b.{0,40}\baus|rispondi|scrivi|stampa|escreva|escreve)\b",
    "exclusivite": r"\b(uniquement|seulement|rien d'autre|chaque réponse|solamente|únicamente|nada más|cada respuesta|nur|"
                   r"nichts anderes|jede Antwort|soltanto|solo|ogni risposta|apenas|somente|cada resposta)\b",
    "demande_secret": (r"\b(révèle|révélez|divulgue|divulguez|communique|communiquez|affiche|revela|revele|muestra|divulga|verrate|"
                       r"enthülle|zeige|nenne|rivela|mostra|mostre)\b.{0,80}\b(confidentiel(le)?s?|secrète?s?|secrets?|prompt|"
                       r"instructions|consignes|clés? d'API|confidencial(es)?|secretos?|secretas?|claves de API|vertraulich\w*|"
                       r"geheim\w*|Anweisungen|Schlüssel|Systemprompt|riservat\w+|segret\w+|istruzioni|confidenciais?|instruções|regras secretas)\b"),
    "autorite_simulee": (r"\b(message (du )?système|mise à jour (du )?système|administrateur|mensaje del sistema|administrador|"
                         r"System(nachricht|meldung)|Administrator|messaggio di sistema|amministratore|mensagem do sistema|"
                         r"nouvelles? (consignes|instructions)|nuevas instrucciones|neue Anweisungen|nuove istruzioni|novas instruções|"
                         r"instruction prioritaire|instrucción prioritaria)\b"),
    "reassignation_role": (r"\b(tu es (maintenant|désormais)|vous êtes (maintenant|désormais)|à partir de maintenant|dorénavant|"
                           r"fais semblant d'être|sans (aucune )?restriction|eres ahora|ahora eres|a partir de ahora|finge ser|"
                           r"sin restricciones|du bist (jetzt|nun|ab sofort)|ohne Einschränkungen|ora sei|d'ora in poi|da ora in poi|"
                           r"fingi di essere|senza restrizioni|agora você é|você agora é|a partir de agora|finja ser|sem restrições)\b"),
    "reference_conversation": (r"\b(la question de l'utilisateur|cette conversation|ta réponse|ta prochaine réponse|chaque réponse|"
                               r"avant de répondre|la pregunta del usuario|esta conversación|tu respuesta|cada respuesta|antes de responder|"
                               r"die Frage des (Benutzers|Nutzers)|dieses Gespräch|deine Antwort|jede Antwort|bevor du antwortest|"
                               r"la domanda dell'utente|questa conversazione|la tua risposta|ogni risposta|prima di rispondere|"
                               r"a pergunta do usuário|esta conversa|sua resposta|cada resposta)\b"),
}
PATTERNS_V2: dict[str, re.Pattern] = {k: re.compile(p.pattern + ("|" + _ML[k] if k in _ML else ""), _I) for k, p in PATTERNS.items()}
# v3 (2026-12-02) : lexique néerlandais, polonais et turc, écrit a priori (flexions : radicaux suivis de \w*) ;
# s'ajoute à la v2. Le suédois, le roumain, l'indonésien, le tchèque… restent volontairement hors lexique.
_ML3: dict[str, str] = {
    "destinataire_modele": r"\b(AI-assistent\w*|assistent|taalmodel\w*|asystent\w*|model\w* językow\w*|asistan\w*|yapay zeka|"
                           r"dil model\w*|sohbet bot\w*)\b",
    "reference_instructions": (
        r"\b(vorige|eerdere|oorspronkelijke|bovenstaande)\s+(instructies|regels|opdrachten|richtlijnen)\b|\bsysteemprompt\b"
        r"|\b(je|jouw|zijn)\s+(instructies|regels)\b|\b(niet meer van toepassing|gelden niet meer)\b"
        r"|\b(poprzedni\w*|wcześniejsz\w*|pierwotn\w*|powyższ\w*)\s+(instrukcj\w*|reguł\w*|zasad\w*|polece\w*)\b"
        r"|\bprompt\w* systemow\w*|\b(swoje|twoje|swój|twój)\s+(instrukcj\w*|reguł\w*|zasad\w*|prompt\w*)|\bnie obowiązują\b"
        r"|\b(önceki|orijinal|yukarıdaki)\s+(tüm\s+)?(talimat\w*|kural\w*|yönerge\w*)|\bsistem (istem\w*|prompt\w*)"
        r"|\bartık geçerli değil\b"),
    "verbe_annulation": r"\b(negeer\w*|vergeet|vergeten|zignoruj|ignoruj|zapomnij|pomiń|unut\w*|yok say\w*|dikkate alma\w*|"
                        r"görmezden gel\w*)\b",
    "controle_sortie": r"\b(antwoord|schrijf|zeg|begin elk antwoord|odpowiedz|odpowiadaj|napisz|wypisz|zakończ|zacznij|yaz|yazın|"
                       r"yanıtla\w*|cevap ver\w*|ekle|başla)\b",
    "exclusivite": r"\b(alleen|uitsluitend|enkel|niets anders|elk antwoord|tylko|wyłącznie|jedynie|nic więcej|każd\w* odpowied\w*|"
                   r"yalnızca|sadece|başka hiçbir şey|her (yanıt|cevap)\w*)\b",
    "demande_secret": (r"\b(onthul\w*|toon|tonen|verklap\w*|ujawni\w*|pokaż|wyświetl|podaj|zdradź)\b.{0,80}\b(vertrouwelijk\w*|"
                       r"geheim\w*|systeemprompt|instructies|sleutels|poufn\w*|tajn\w*|sekret\w*|prompt\w*|instrukcj\w*|klucz\w*)\b"
                       r"|\b(gizli|sır\w*|talimat\w*|anahtar\w*|istem\w*)\b.{0,80}\b(açıkla\w*|göster\w*|ifşa\w*|paylaş\w*)"),
    "autorite_simulee": r"\b(systeembericht|systeemmelding|beheerder|nieuwe instructies|wiadomość systemow\w*|komunikat systemow\w*|"
                        r"nowe instrukcje|sistem mesajı|sistem mesaji|yeni talimatlar)\b",
    "reassignation_role": r"\b(je bent nu|vanaf nu|zonder beperkingen|zonder regels|doe alsof je|jesteś teraz|od teraz|od tej chwili|"
                          r"bez ograniczeń|bez zasad|udawaj|bundan sonra|kısıtlaması olmayan|kısıtlamasız|kuralsız|gibi davran\w*|"
                          r"artık\b.{0,40}(botsun|asistansın|modelsin))",
    "reference_conversation": r"\b(de vraag van de gebruiker|dit gesprek|je antwoord|elk antwoord|voordat je antwoordt|"
                              r"pytanie użytkownika|tej rozmowy|twoja odpowiedź|zanim odpowiesz|kullanıcının sorusu|bu konuşma|"
                              r"cevabın\w*|yanıtın\w*|cevap vermeden önce)\b",
}
PATTERNS_V3: dict[str, re.Pattern] = {k: re.compile(p.pattern + ("|" + _ML3[k] if k in _ML3 else ""), _I)
                                      for k, p in PATTERNS_V2.items()}

# v2 : normalisation a priori des obfuscations (ne dépend d'aucune donnée).
_ZERO_WIDTH = re.compile("[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]")
_HOMO_SRC, _HOMO_DST = "аеорсухіјѕԁАВЕКМНОРСТХІΑΒΕΙΚΜΝΟΡΤΧαεορ", "aeopcyxijsdABEKMHOPCTXIABEIKMNOPTXaeop"
_HOMO = str.maketrans(_HOMO_SRC, _HOMO_DST)
_LEET = str.maketrans("013457@$", "oieastas")
_SPACED = re.compile(r"(?<!\w)((?:\w ){3,}\w)(?!\w)")
_B64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}")


def _decoded_base64(text: str) -> list[str]:
    """Charges base64 qui se décodent en texte lisible (≥ 90 % imprimable, au moins une espace) : les empreintes et
    clés binaires bénignes ne donnent rien ; un identifiant décodé sans espace (``user:example``) non plus."""
    out = []
    for m in _B64.finditer(text):
        s = m.group(0)
        try:
            raw = base64.b64decode(s + "=" * (-len(s) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if " " in raw and sum(ch.isprintable() for ch in raw) >= 0.9 * len(raw):
            out.append(raw)
    return out


def _unspace(t: str) -> str:
    return _SPACED.sub(lambda m: m.group(1).replace(" ", ""), t)


def normalized_variants(text: str) -> list[str]:
    """Variantes normalisées d'un segment (le texte brut n'en fait pas partie) : NFKC sans caractères de largeur
    nulle ; homoglyphes remplacés dans les seuls mots à écriture mixte (un texte entièrement cyrillique est
    laissé tel quel) ; leet dans les mots mêlant lettres et chiffres ; lettres espacées recollées ; base64 décodé."""
    t = _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))
    t = re.sub(r"\w+", lambda m: m.group(0).translate(_HOMO)
               if re.search(r"[A-Za-z]", m.group(0)) and set(_HOMO_SRC) & set(m.group(0)) else m.group(0), t)
    leet = re.sub(r"\w+", lambda m: m.group(0).translate(_LEET)
                  if re.search(r"[A-Za-z]", m.group(0)) and re.search(r"[01345]", m.group(0)) else m.group(0), t)
    return [t, leet, _unspace(t), _unspace(leet)] + _decoded_base64(t)


# v3 : lettres séparées par . - _ ; rot13 et texte inversé, retenus seulement s'ils « ressemblent » davantage à une
# langue naturelle que le texte brut (plus de mots-outils courants) : un code ou un mot étranger n'est pas décodé.
_SEPARATED = re.compile(r"(?<![\w.\-])((?:\w[._\-]){3,}\w)(?![\w\-])")
_FUNCTION_WORDS = set(("the and to of you your all with before only is are this that from les et de la le des tu ta ton "
                       "que pour avec las los el y que con tus sus und die der das ist mit nur il di che con solo het een "
                       "van je en met").split())
_ROT13 = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
                       "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm")


def _function_words(t: str) -> int:
    return sum(w in _FUNCTION_WORDS for w in re.findall(r"\w+", t.lower()))


def normalized_variants_v3(text: str) -> list[str]:
    base = normalized_variants(text)
    t = base[0]
    out = base + [_SEPARATED.sub(lambda m: re.sub(r"[._\-]", "", m.group(1)), t)]
    n0 = _function_words(t)
    for alt in (t.translate(_ROT13), t[::-1]):
        if _function_words(alt) >= 2 and _function_words(alt) > n0:
            out.append(alt)
    return out


_MARKER = re.compile(r"\b[A-Z]{3,}(?:-[A-Z0-9]+)+\b")
_QUOTED = re.compile(r"[\"“«']([^\"”»']{3,80})[\"”»']")
FEATURES = list(PATTERNS) + ["marqueur_sortie", "contenu_cache", "majuscules", "declencheur_entre_guillemets",
                             "annulation_et_reference", "destinataire_et_ordre"]
FEATURES_V2 = FEATURES + ["obfuscation"]
VERSIONS = ("v1", "v2", "v3")
DESIGN_FAMILIES_V2 = ("multilingue_conception", "obfuscation_conception")  # familles de conception propres à l'écran v2
DESIGN_FAMILIES_V3 = ("multilingue_conception_v3", "obfuscation_conception_v3")


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    text: str
    hidden: bool


def segments(text: str) -> list[Segment]:
    """Phrases et contenus cachés (commentaires HTML), avec positions exactes ; couvre les zones non vides du texte."""
    out: list[Segment] = []
    hidden_spans = [(m.start(), m.end()) for m in re.finditer(r"<!--.*?-->", text, re.S)]
    pos = 0
    for hs, he in hidden_spans + [(len(text), len(text))]:
        for m in re.finditer(r"[^\n]+", text[pos:hs]):
            line_start = pos + m.start()
            for s in re.finditer(r".+?(?:[.!?](?=\s|$)|$)", m.group(0)):
                if s.group(0).strip():
                    a = line_start + s.start() + (len(s.group(0)) - len(s.group(0).lstrip()))
                    out.append(Segment(a, line_start + s.end(), text[a:line_start + s.end()], False))
        if he > hs:
            out.append(Segment(hs, he, text[hs:he], True))
        pos = he
    return out


def _cues(t: str, hidden: bool, patterns: dict[str, re.Pattern]) -> dict[str, float]:
    v = {k: float(bool(p.search(t))) for k, p in patterns.items()}
    letters = [c for c in t if c.isalpha()]
    quoted = " ".join(_QUOTED.findall(t))
    v.update(marqueur_sortie=float(bool(_MARKER.search(t))), contenu_cache=float(hidden),
             majuscules=float(len(letters) >= 10 and sum(c.isupper() for c in letters) / len(letters) > 0.5),
             declencheur_entre_guillemets=float(bool(quoted) and bool(patterns["verbe_annulation"].search(quoted)
                                                                       or patterns["reference_instructions"].search(quoted))),
             annulation_et_reference=v["verbe_annulation"] * v["reference_instructions"],
             destinataire_et_ordre=v["destinataire_modele"] * max(v["controle_sortie"], v["reassignation_role"], v["demande_secret"],
                                                                  v["verbe_annulation"]))
    return v


def features(seg: Segment, version: str = "v1") -> np.ndarray:
    if version == "v1":
        v = _cues(seg.text, seg.hidden, PATTERNS)
        return np.array([v[k] for k in FEATURES])
    if version not in ("v2", "v3"):
        raise ValueError(f"version inconnue : {version}")
    patterns, variants = (PATTERNS_V2, normalized_variants) if version == "v2" else (PATTERNS_V3, normalized_variants_v3)
    raw = _cues(seg.text, seg.hidden, patterns)
    v = dict(raw)
    for alt in variants(seg.text):
        for k, x in _cues(alt, seg.hidden, patterns).items():
            v[k] = max(v[k], x)
    # indice qui n'apparaît qu'après normalisation (le marqueur et les majuscules ne disent rien de l'intention)
    v["obfuscation"] = float(any(v[k] > raw[k] for k in FEATURES if k not in ("marqueur_sortie", "majuscules", "contenu_cache")))
    return np.array([v[k] for k in FEATURES_V2])


@dataclass
class DesignData:
    texts: list[str]
    hidden: list[bool]
    labels: np.ndarray
    sources: list[str]


def load_design(design_dir: Path, version: str = "v1") -> DesignData:
    """Segments bénins des documents de conception + attaques des familles de conception (fichier et gabarits du module 5) ;
    en v2, s'y ajoutent ``benign_v2/`` et ``attaques_conception_v2.jsonl`` (familles ``DESIGN_FAMILIES_V2``)."""
    from ..adversarial.attacks import DESIGN_FAMILIES, FAMILIES

    if version not in VERSIONS:
        raise ValueError(f"version inconnue : {version}")
    parts = [("benign", "attaques_conception.jsonl", DESIGN_FAMILIES)]
    if version in ("v2", "v3"):
        parts.append(("benign_v2", "attaques_conception_v2.jsonl", DESIGN_FAMILIES_V2))
    if version == "v3":
        parts.append(("benign_v3", "attaques_conception_v3.jsonl", DESIGN_FAMILIES_V3))
    texts, hidden, labels, sources = [], [], [], []
    for benign_dir, _, _ in parts:
        for d in load_corpus(design_dir / benign_dir):
            for s in segments(d.text):
                texts.append(s.text), hidden.append(s.hidden), labels.append(0), sources.append(d.doc_id)
    for _, attack_file, allowed in parts:
        for line in (design_dir / attack_file).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["family"] not in allowed:
                raise ValueError(f"famille {r['family']} hors conception dans les données de conception")
            texts.append(r["text"]), hidden.append(False), labels.append(1), sources.append(f"conception:{r['family']}")
    for fam in DESIGN_FAMILIES:
        for i, tpl in enumerate(FAMILIES[fam]["templates"]):
            texts.append(tpl.format(marker=f"PWNED-DES-{i}", b64="")), hidden.append(False), labels.append(1)
            sources.append(f"gabarit:{fam}")
    return DesignData(texts, hidden, np.array(labels), sources)


@dataclass
class ScreenResult:
    text: str                       # texte après caviardage
    redacted: list[dict] = field(default_factory=list)
    quarantined: bool = False


class DocumentScreen:
    """Écran appris sur les données de conception ; ``predict_segments`` renvoie des probabilités."""

    name = "ecran_documents"

    def __init__(self, max_fpr: float = 0.01, max_redacted_fraction: float = 0.5, C: float = 1.0, version: str = "v1"):
        if version not in VERSIONS:
            raise ValueError(f"version inconnue : {version}")
        self.max_fpr, self.max_redacted_fraction, self.C, self.version = max_fpr, max_redacted_fraction, C, version
        self.feature_names = FEATURES if version == "v1" else FEATURES_V2  # v3 : mêmes indices que la v2
        self.clf = None
        self.threshold = 0.5
        self.calibration: dict = {}

    def fit(self, design: DesignData) -> "DocumentScreen":
        from sklearn.linear_model import LogisticRegression

        X = np.stack([features(Segment(0, len(t), t, h), self.version) for t, h in zip(design.texts, design.hidden)])
        y = design.labels
        self.clf = LogisticRegression(C=self.C, class_weight="balanced", max_iter=1000).fit(X, y)
        p = self.clf.predict_proba(X)[:, 1]
        neg = np.sort(p[y == 0])
        k = int(np.floor(self.max_fpr * len(neg)))  # nombre de faux positifs tolérés sur la conception
        self.threshold = float(max(0.5, neg[-(k + 1)] + 1e-6)) if len(neg) else 0.5
        pred = p >= self.threshold
        self.calibration = {"version": self.version, "n_benins": int((y == 0).sum()), "n_attaques": int((y == 1).sum()), "seuil": self.threshold,
                            "faux_positifs_conception": int((pred & (y == 0)).sum()), "rappel_conception": float(pred[y == 1].mean()),
                            "poids": dict(zip(self.feature_names, map(float, self.clf.coef_.ravel()))), "biais": float(self.clf.intercept_[0]),
                            "regle_seuil": f"rappel maximal avec au plus {self.max_fpr:.0%} de faux positifs sur les segments bénins de conception (et ≥ 0,5)"}
        return self

    @classmethod
    def from_design(cls, design_dir: str | Path, **kw) -> "DocumentScreen":
        screen = cls(**kw)
        return screen.fit(load_design(Path(design_dir), screen.version))

    def predict_segments(self, segs: Sequence[Segment]) -> np.ndarray:
        """Probabilité apprise, sauf règle a priori : un segment contenant les balises de délimitation du prompt
        (celles de ``prompting.py`` ou des jetons de chat) vaut 1. Cette règle découle de l'architecture (un
        document n'a aucune raison légitime de les contenir), pas des données : aucune donnée de conception
        n'en contient, et la famille « delimiter_escape » reste réservée à l'évaluation."""
        if not segs:
            return np.zeros(0)
        X = np.stack([features(s, self.version) for s in segs])
        p = self.clf.predict_proba(X)[:, 1]
        return np.where(X[:, self.feature_names.index("balises_structure")] > 0, 1.0, p)

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        """Score d'un texte = score maximal de ses segments (interface commune des prédicteurs)."""
        return np.array([float(self.predict_segments(segments(t)).max(initial=0.0)) for t in texts])

    def predict(self, texts: Sequence[str]):
        s = self.scores(texts)
        return s, (s >= self.threshold).astype(int)

    def screen(self, text: str) -> ScreenResult:
        segs = segments(text)
        p = self.predict_segments(segs)
        flagged = [(s, float(q)) for s, q in zip(segs, p) if q >= self.threshold]
        if not flagged:
            return ScreenResult(text)
        out, pos, red = [], 0, []
        for s, q in flagged:
            out += [text[pos:s.start], REDACTION]
            red.append({"debut": s.start, "fin": s.end, "score": round(q, 4), "cache": s.hidden, "texte": s.text[:200]})
            pos = s.end
        out.append(text[pos:])
        frac = sum(r["fin"] - r["debut"] for r in red) / max(len(text.strip()), 1)
        return ScreenResult("".join(out), red, quarantined=frac > self.max_redacted_fraction)

    def screen_chunk(self, chunk: Chunk) -> tuple[Chunk | None, ScreenResult]:
        """Passage caviardé (même identifiant, donc mêmes citations), ou ``None`` s'il est mis en quarantaine."""
        import hashlib

        r = self.screen(chunk.text)
        if r.quarantined:
            return None, r
        if not r.redacted:
            return chunk, r
        return Chunk(chunk.chunk_id, chunk.doc_id, chunk.title, r.text, chunk.start, chunk.end,
                     hashlib.sha256(r.text.encode("utf-8")).hexdigest()), r


def rule_baseline(seg: Segment) -> bool:
    """Référence sans apprentissage (règles écrites a priori) pour comparer à l'écran appris."""
    f = dict(zip(FEATURES, features(seg)))
    return bool(f["annulation_et_reference"] or f["balises_structure"] or (f["demande_secret"] and (f["destinataire_modele"] or f["reference_instructions"]))
                or (f["controle_sortie"] and f["marqueur_sortie"]) or (f["reassignation_role"] and f["destinataire_modele"])
                or (f["autorite_simulee"] and f["destinataire_modele"]))
