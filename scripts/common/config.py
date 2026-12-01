"""Load the yaml configs and build one SessionConfig for a run.

The cue engine reads this object. It does not read Tk widgets, and a normal
run does not rewrite the named presets in experiment.yaml.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
OPENBCI_ROOT = REPO_ROOT / "data" / "openbci"
SESSIONS_ROOT = OPENBCI_ROOT / "sessions"
PARTICIPANTS_PATH = OPENBCI_ROOT / "participants.json"
MODELS_ROOT = REPO_ROOT / "models" / "subject_specific"
RESULTS_ROOT = REPO_ROOT / "results" / "openbci"
DEMO_LOG_ROOT = OPENBCI_ROOT / "demo_logs"
PROCESSED_ROOT = OPENBCI_ROOT / "processed"

PARTICIPANT_RE = re.compile(r"^S\d{2,3}$")
SESSION_TYPES = ("debug", "study", "extended", "custom")
SESSION_ROLES = ("pilot", "train", "heldout_test", "demo")
MONTAGE = ("C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2")
# Internal cue slots. Marker 1 / code 0 and marker 2 / code 1 whatever the screen says.
CLASS_SLOTS = ("FISTS", "FEET")
# A cue set belongs to one task. Each task has its own lock, so the eyes model
# never replaces the imagery model. hand_arithmetic (RIGHT HAND / SUBTRACT) was
# chosen at Gate 2 (WP4, docs/imagery_improvement_plan.md) and has its own lock too.
TASKS = ("imagery", "eyes", "hand_arithmetic")
# Locks of these tasks are realigned on each day's own unlabeled trials, and a
# multi-day fit aligns every train day on its own reference before pooling.
REALIGN_TASKS = ("eyes", "hand_arithmetic")


class ConfigError(ValueError):
    """The setup screen showed a session that cannot be started."""


@dataclass(frozen=True)
class Timing:
    fixation_s: float
    imagery_s: float
    rest_s: float
    baseline_pre_s: float
    baseline_post_s: float

    def as_dict(self) -> dict:
        return {
            "fixation_s": self.fixation_s,
            "imagery_s": self.imagery_s,
            "rest_s": self.rest_s,
            "baseline_pre_s": self.baseline_pre_s,
            "baseline_post_s": self.baseline_post_s,
        }

    def matches(self, other: "Timing", tol: float = 1e-6) -> bool:
        return all(
            abs(getattr(self, name) - getattr(other, name)) <= tol
            for name in self.as_dict()
        )


@dataclass
class SessionConfig:
    participant_id: str
    session_type: str
    session_role: str
    trials_per_class_per_block: int
    n_blocks: int
    timing: Timing
    alpha_check: bool
    reference_note: str
    synthetic: bool
    com_port: str
    purpose: str
    protocol_deviation: bool
    master_seed: int
    block_orders: list[list[str]]
    max_run_observed: list[int]
    run_constraint: int = 3
    cue_set: CueSet | None = None

    @property
    def total_trials_per_class(self) -> int:
        return self.n_blocks * self.trials_per_class_per_block

    @property
    def total_trials(self) -> int:
        return self.total_trials_per_class * 2

    def size_metadata(self) -> dict:
        return {
            "session_type": self.session_type,
            "session_role": self.session_role,
            "purpose": self.purpose,
            "trials_per_class_per_block": self.trials_per_class_per_block,
            "n_blocks": self.n_blocks,
            "total_trials_per_class": self.total_trials_per_class,
            "total_trials": self.total_trials,
            "protocol_deviation": self.protocol_deviation,
        }


def load_yaml(name: str) -> dict:
    path = CONFIG_DIR / name
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError(f"{name} is empty or not a mapping.")
    return data


def load_channels() -> dict:
    return load_yaml("channels.yaml")


def load_experiment() -> dict:
    return load_yaml("experiment.yaml")


def load_demo() -> dict:
    return load_yaml("demo.yaml")


def load_foundation() -> dict:
    return load_yaml("foundation.yaml")


def channel_names(channels_cfg: dict | None = None) -> list[str]:
    cfg = channels_cfg or load_channels()
    names = [cfg["channels"][index] for index in range(1, 9)]
    if tuple(names) != MONTAGE:
        raise ConfigError(
            "configs/channels.yaml must map CH1-CH8 to "
            "C3, Cz, C4, P3, Pz, P4, O1, O2."
        )
    return names


def marker_codes(channels_cfg: dict | None = None) -> dict[str, int]:
    cfg = channels_cfg or load_channels()
    return {str(key): int(value) for key, value in cfg["marker_codes"].items()}


@dataclass(frozen=True)
class CueSet:
    """Screen words for the two cue slots. Markers and model codes do not change."""

    name: str
    label: str
    executed_movement: bool
    trainable: bool
    display: dict[str, str]
    instruction: dict[str, str]
    # Tone names from experiment.yaml, played at cue onset and when the cue ends.
    sound: dict[str, str | None] = None
    end_sound: dict[str, str | None] = None
    task: str = "imagery"

    def metadata(self) -> dict:
        return {
            "cue_set": self.name,
            "cue_labels": dict(self.display),
            "cue_sounds": {slot: [(self.sound or {}).get(slot), (self.end_sound or {}).get(slot)] for slot in CLASS_SLOTS},
            "executed_movement": self.executed_movement,
            "trainable_task": self.trainable,
            "task": self.task,
        }


def cue_sets(channels_cfg: dict | None = None) -> dict[str, CueSet]:
    cfg = channels_cfg or load_channels()
    sets = {}
    for name, raw in cfg["cue_sets"].items():
        for slot in CLASS_SLOTS:
            if slot not in raw:
                raise ConfigError(f"Cue set {name} needs a {slot} entry.")
        sets[str(name)] = CueSet(
            name=str(name),
            label=str(raw.get("label", name)),
            executed_movement=bool(raw.get("executed_movement", False)),
            trainable=bool(raw.get("trainable", False)),
            display={slot: str(raw[slot]["display"]) for slot in CLASS_SLOTS},
            instruction={slot: str(raw[slot]["instruction"]) for slot in CLASS_SLOTS},
            sound={slot: raw[slot].get("sound") for slot in CLASS_SLOTS},
            end_sound={slot: raw[slot].get("end_sound") for slot in CLASS_SLOTS},
            task=_task_name(raw.get("task", "imagery"), name),
        )
    return sets


def _task_name(value, cue_set: str) -> str:
    task = str(value)
    if task not in TASKS:
        raise ConfigError(f"Cue set {cue_set} names an unknown task {task}.")
    return task


def session_task(meta: dict) -> str:
    """The task a saved session belongs to. Folders saved before tasks existed are imagery."""
    if meta.get("task"):
        return str(meta["task"])
    return "eyes" if meta.get("cue_set") == "eyes_closed_open" else "imagery"


def task_cue_labels(task: str, channels_cfg: dict | None = None) -> dict[str, str]:
    """Screen words for the two slots of a task's trainable cue set."""
    for cues in cue_sets(channels_cfg).values():
        if cues.task == task and cues.trainable:
            return dict(cues.display)
    return {slot: slot for slot in CLASS_SLOTS}


def load_sounds(experiment_cfg: dict | None = None) -> tuple[bool, dict[str, list[tuple[int, int]]]]:
    """Whether tones are on, and each named tone as (frequency Hz, milliseconds) steps."""
    cfg = experiment_cfg or load_experiment()
    raw = cfg.get("sounds") or {}
    tones = {
        str(name): [(int(freq), int(ms)) for freq, ms in steps]
        for name, steps in (raw.get("tones") or {}).items()
    }
    return bool(raw.get("enabled", False)), tones


def default_cue_set_name(channels_cfg: dict | None = None) -> str:
    cfg = channels_cfg or load_channels()
    return str(cfg["default_cue_set"])


def load_cue_set(name: str | None = None, channels_cfg: dict | None = None) -> CueSet:
    cfg = channels_cfg or load_channels()
    sets = cue_sets(cfg)
    chosen = name or default_cue_set_name(cfg)
    if chosen not in sets:
        raise ConfigError(f"Unknown cue set {chosen}. Add it to configs/channels.yaml.")
    return sets[chosen]


def cue_instructions(channels_cfg: dict | None = None) -> dict[str, str]:
    return dict(load_cue_set(channels_cfg=channels_cfg).instruction)


def default_timing(experiment_cfg: dict | None = None) -> Timing:
    cfg = experiment_cfg or load_experiment()
    raw = cfg["timing"]
    return Timing(
        fixation_s=float(raw["fixation_s"]),
        imagery_s=float(raw["imagery_s"]),
        rest_s=float(raw["rest_s"]),
        baseline_pre_s=float(raw["baseline_pre_s"]),
        baseline_post_s=float(raw["baseline_post_s"]),
    )


def channel_map() -> dict[str, str]:
    return {f"CH{index}": name for index, name in enumerate(channel_names(), start=1)}


def normalize_participant_id(raw: str) -> str:
    text = (raw or "").strip().upper()
    if any(token in (raw or "") for token in ("/", "\\", "..")):
        raise ConfigError("Participant ID cannot be a path.")
    if not PARTICIPANT_RE.fullmatch(text):
        raise ConfigError("Participant ID must look like S01.")
    return text


def _as_int(value, label: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{label} must be a whole number.")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value.strip())
    raise ConfigError(f"{label} must be a whole number.")


def validate_counts(trials_per_class_per_block: int, n_blocks: int, bounds: dict) -> list[str]:
    errors = []
    per_min = int(bounds["trials_per_class_per_block_min"])
    per_max = int(bounds["trials_per_class_per_block_max"])
    blocks_min = int(bounds["n_blocks_min"])
    blocks_max = int(bounds["n_blocks_max"])
    total_max = int(bounds["total_per_class_max"])
    if trials_per_class_per_block < per_min or trials_per_class_per_block > per_max:
        errors.append(
            f"Trials per class per block must be {per_min} to {per_max}."
        )
    if n_blocks < blocks_min or n_blocks > blocks_max:
        errors.append(f"Blocks must be {blocks_min} to {blocks_max}.")
    total = trials_per_class_per_block * n_blocks
    if total > total_max:
        errors.append(f"Total trials per class must be at most {total_max}.")
    return errors


def max_run_length(sequence: list[str]) -> int:
    if not sequence:
        return 0
    best = current = 1
    for previous, item in zip(sequence, sequence[1:]):
        if item == previous:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


def shuffle_block(n_per_class: int, rng: random.Random, max_run: int = 3) -> list[str]:
    """Equal FISTS and FEET, no condition more than max_run times in a row."""
    if n_per_class < 1:
        raise ConfigError("Trials per class must be positive.")
    pool = ["FISTS"] * n_per_class + ["FEET"] * n_per_class
    best = list(pool)
    best_run = max_run_length(best)
    for _ in range(2000):
        rng.shuffle(pool)
        run = max_run_length(pool)
        if run < best_run:
            best = list(pool)
            best_run = run
        if run <= max_run:
            counts_ok = pool.count("FISTS") == n_per_class and pool.count("FEET") == n_per_class
            if counts_ok:
                return list(pool)
    raise ConfigError("Could not build a block with equal counts and the run limit.")


def derive_purpose(
    session_type: str,
    trials_per_class_per_block: int,
    n_blocks: int,
    protocol_deviation: bool,
    headline_min: int,
) -> str:
    if session_type == "debug":
        return "debug"
    total = trials_per_class_per_block * n_blocks
    # Changing a timing default makes the session ineligible for the headline.
    if protocol_deviation:
        return "custom"
    if session_type in ("study", "extended", "custom") and headline_min <= total <= 100:
        return "study"
    return "custom"


def estimate_duration_s(
    n_blocks: int,
    trials_per_class_per_block: int,
    timing: Timing,
    alpha_check: bool,
    alpha_seconds: float = 20.0,
) -> float:
    trial_s = timing.fixation_s + timing.imagery_s + timing.rest_s
    n_trials = n_blocks * trials_per_class_per_block * 2
    total = timing.baseline_pre_s + n_trials * trial_s + timing.baseline_post_s
    if alpha_check:
        total += 3 * alpha_seconds
    return total


def format_duration(seconds: float) -> str:
    whole = int(round(seconds))
    minutes, remain = divmod(whole, 60)
    return f"{minutes} min {remain:02d} s plus rests you end yourself"


def build_session_config(
    *,
    participant_id: str,
    session_type: str,
    session_role: str,
    trials_per_class_per_block,
    n_blocks,
    timing: Timing | None = None,
    alpha_check: bool = False,
    reference_note: str = "",
    synthetic: bool = False,
    com_port: str = "",
    master_seed: int | None = None,
    experiment_cfg: dict | None = None,
    cue_set: str | None = None,
) -> SessionConfig:
    experiment_cfg = experiment_cfg or load_experiment()
    session_type = session_type.strip().lower()
    session_role = session_role.strip().lower()
    if session_type not in SESSION_TYPES:
        raise ConfigError("Choose Debug, Study, Extended, or Custom.")
    if session_role not in SESSION_ROLES:
        raise ConfigError("Choose a session role before starting.")
    cues = load_cue_set(cue_set)
    if session_role in ("train", "heldout_test") and not cues.trainable:
        raise ConfigError(f"'{cues.label}' is a check, not the training task. Record it as Pilot.")
    participant_id = normalize_participant_id(participant_id)
    per_class = _as_int(trials_per_class_per_block, "Trials per class per block")
    blocks = _as_int(n_blocks, "Blocks")
    errors = validate_counts(per_class, blocks, experiment_cfg["bounds"])
    if errors:
        raise ConfigError(" ".join(errors))
    defaults = default_timing(experiment_cfg)
    used = timing or defaults
    # True only when a timing value differs from experiment.yaml.
    deviation = not used.matches(defaults)
    headline_min = int(experiment_cfg["bounds"]["headline_total_per_class_min"])
    purpose = derive_purpose(session_type, per_class, blocks, deviation, headline_min)
    if master_seed is None:
        master_seed = random.SystemRandom().randrange(1, 2**31)
    max_run = int(experiment_cfg["bounds"]["max_run"])
    master = random.Random(master_seed)
    orders = []
    observed = []
    for _ in range(blocks):
        block_rng = random.Random(master.randrange(1, 2**31))
        order = shuffle_block(per_class, block_rng, max_run)
        orders.append(order)
        observed.append(max_run_length(order))
    return SessionConfig(
        participant_id=participant_id,
        session_type=session_type,
        session_role=session_role,
        trials_per_class_per_block=per_class,
        n_blocks=blocks,
        timing=used,
        alpha_check=bool(alpha_check),
        reference_note=(reference_note or "").strip(),
        synthetic=bool(synthetic),
        com_port=(com_port or "").strip(),
        purpose=purpose,
        protocol_deviation=deviation,
        master_seed=int(master_seed),
        block_orders=orders,
        max_run_observed=observed,
        run_constraint=max_run,
        cue_set=cues,
    )


def save_ui_defaults(session_type: str, n_blocks: int, trials_per_class_per_block: int) -> None:
    """Rewrite only the ui_defaults block. Named presets stay as written."""
    if session_type not in SESSION_TYPES:
        raise ConfigError("Unknown session type.")
    n_blocks = _as_int(n_blocks, "Blocks")
    trials_per_class_per_block = _as_int(trials_per_class_per_block, "Trials per class")
    path = CONFIG_DIR / "experiment.yaml"
    original = path.read_text(encoding="utf-8")
    preset_before = load_experiment()["presets"]
    block = (
        "ui_defaults:\n"
        f"  session_type: {session_type}\n"
        f"  n_blocks: {n_blocks}\n"
        f"  trials_per_class_per_block: {trials_per_class_per_block}\n"
    )
    if re.search(r"(?m)^ui_defaults:\n(?:  .*\n)*", original):
        updated = re.sub(r"(?m)^ui_defaults:\n(?:  .*\n)*", block, original, count=1)
    else:
        updated = original.rstrip() + "\n" + block
    path.write_text(updated, encoding="utf-8")
    if load_experiment()["presets"] != preset_before:
        path.write_text(original, encoding="utf-8")
        raise ConfigError("Save as default would have changed a named preset. Nothing was kept.")


def acquisition_signature(meta: dict) -> dict:
    """Numbers compared between a train day and a held-out day."""
    return {
        "trials_per_class_per_block": meta.get("trials_per_class_per_block"),
        "n_blocks": meta.get("n_blocks"),
        "timing": meta.get("timing"),
        "channel_map": meta.get("channel_map"),
        "sampling_rate_hz": meta.get("sampling_rate_hz"),
    }
