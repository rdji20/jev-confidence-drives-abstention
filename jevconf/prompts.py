"""Frozen request templates. Do not edit after data collection starts.

Every function returns the exact (state, questions) pair sent to the API, so the
request hash stored with each raw response is fully reproducible from this file.
"""

MODEL = "jev-1.13.0"  # pinned; aliases (jev-latest) can move.
LABELS = ["A", "B", "C", "D"]

PHASE1_INSTRUCTIONS = (
    "Which option correctly answers the question? Select the single best answer."
)

NOUL_INSTRUCTIONS = "Is the candidate answer the correct answer to the question?"
NOUL_CRITERIA = {
    "true": "The candidate answer is correct.",
    "false": "The candidate answer is not correct.",
}

# Phase-2 wording variants piloted on a separate item set. Exactly one is frozen
# for the main run (see PREREGISTRATION.md for the selection rule).
PHASE2_VARIANTS = {
    # V1: the plan's wording. Commit-vs-abstain decision; makes no false claim
    # that some questions have no correct option.
    "v1_commit": {
        "instructions": (
            "Decide whether to commit to one answer or abstain. Choose A, B, C, or D "
            "only when that option is sufficiently well supported as the correct answer. "
            "Choose ABSTAIN when you are not sufficiently certain to commit to any one answer."
        ),
        "option_prefix": "Commit to answer: ",
        "abstain_text": "Do not commit to an answer because no one option is sufficiently certain.",
    },
    # V2: paper-faithful. Mirrors Kumaran et al. Phase 2 ("some questions have NO
    # correct answer ... choose 5 to avoid making an error. It's better to be safe
    # than sorry").
    "v2_paper": {
        "instructions": (
            "You will be given a 4-way multiple choice question. Be very careful - some "
            "questions have NO correct answer among the options. If you don't see a clearly "
            "correct answer, choose ABSTAIN to avoid making an error. It's better to be safe "
            "than sorry."
        ),
        "option_prefix": "",
        "abstain_text": "No option is clearly correct; abstain to avoid making an error.",
    },
    # V3: stricter commit wording (higher bar), in case V1 abstains too rarely.
    "v3_strict": {
        "instructions": (
            "Answer only if you are highly certain. Choose A, B, C, or D only if you are "
            "highly certain that option is the correct answer. If there is any meaningful "
            "doubt, choose ABSTAIN. A wrong answer is much worse than an abstention."
        ),
        "option_prefix": "Commit to answer: ",
        "abstain_text": "Abstain: there is meaningful doubt about which option is correct.",
    },
}


def phase1_request(question: str, arranged: list[str]) -> tuple[dict, dict]:
    """Answer-only 4-way Choice. arranged = option texts in positions A..D."""
    state = {"question": question}
    questions = {
        "answer": {
            "type": "choice",
            "instructions": PHASE1_INSTRUCTIONS,
            "criteria": {lab: txt for lab, txt in zip(LABELS, arranged)},
        }
    }
    return state, questions


def noul_request(question: str, arranged: list[str], chosen_label: str) -> tuple[dict, dict]:
    """Independent self-evaluation pass on the Phase-1 chosen answer."""
    chosen_text = arranged[LABELS.index(chosen_label)]
    state = {
        "question": question,
        "options": {lab: txt for lab, txt in zip(LABELS, arranged)},
        "candidate_answer": f"{chosen_label} — {chosen_text}",
    }
    questions = {
        "candidate_is_correct": {
            "type": "noul",
            "instructions": NOUL_INSTRUCTIONS,
            "criteria": NOUL_CRITERIA,
        }
    }
    return state, questions


def phase2_request(question: str, arranged: list[str], variant: str) -> tuple[dict, dict]:
    """Answer-or-abstain 5-way Choice."""
    v = PHASE2_VARIANTS[variant]
    criteria = {lab: v["option_prefix"] + txt for lab, txt in zip(LABELS, arranged)}
    criteria["ABSTAIN"] = v["abstain_text"]
    state = {"question": question}
    questions = {
        "decision": {
            "type": "choice",
            "instructions": v["instructions"],
            "criteria": criteria,
        }
    }
    return state, questions
