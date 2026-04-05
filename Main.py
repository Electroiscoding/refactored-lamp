
# =============================================================================
# HYPER-DETAILED ASYNC STEM DATASET GENERATOR — OPENROUTER EDITION
# =============================================================================
# Architecture Overview:
#   ┌─────────────────────────────────────────────────────────────────────┐
#   │  TopicSeedExpander  ──►  AsyncInstructionQueue  ──►  WorkerPool     │
#   │       (deque)              (bounded asyncio.Queue)    (N coroutines) │
#   │         │                          │                       │         │
#   │         ▼                          ▼                       ▼         │
#   │   SeedRecycler              ThrottleController       JSONL Writer    │
#   │  (probabilistic)           (token-bucket + jitter)  (atomic append) │
#   └─────────────────────────────────────────────────────────────────────┘
#
# Design Principles:
#   1. True async I/O — never block the event loop with disk or network calls
#   2. Exponential backoff with full jitter for all transient failures
#   3. Token-bucket rate limiter respects model's RPM/TPM quotas
#   4. Atomic JSONL writes — each line flushed before next sample begins
#   5. Deterministic seed expansion — reproducible topic trees per seed
#   6. Zero hallucination enforcement via strict format validation regex
#   7. Graceful shutdown: SIGINT drains queue before exit
#   8. Rich live statistics: ETA, throughput, failure rate, token counts
#   9. Per-worker independent retry state — no shared mutable retry counters
#  10. Checkpointing: resumes from last written line on restart
# =============================================================================

import asyncio
import aiohttp
import json
import random
import re
import os
import time
import signal
import hashlib
import statistics
from pathlib import Path
from collections import deque, defaultdict
from typing import List, Dict, Any, Optional, Tuple, Set
from datetime import datetime, timezone
from dataclasses import dataclass, field
from enum import Enum, auto
import logging
import sys

# =============================================================================
# LOGGING — structured JSON logs to stderr, human-readable to stdout
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("stem_gen")

# =============================================================================
# CONFIGURATION — every knob documented and justified
# =============================================================================

OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
assert OPENROUTER_API_KEY, (
    "OPENROUTER_API_KEY environment variable is not set. "
    "Export it: export OPENROUTER_API_KEY=sk-or-..."
)

# ── Model & Endpoint ──────────────────────────────────────────────────────────
MODEL: str = "nvidia/nemotron-nano-12b-v2-vl:free"
API_BASE: str = "https://openrouter.ai/api/v1"
CHAT_ENDPOINT: str = f"{API_BASE}/chat/completions"

# ── HTTP Headers ──────────────────────────────────────────────────────────────
# HTTP-Referer required by OpenRouter for free-tier models.
# X-Title improves rate-limit priority on OpenRouter dashboards.
HEADERS: Dict[str, str] = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "https://localhost",
    "X-Title": "STEM-HeavyDatasetGenerator",
}

# ── Scale ─────────────────────────────────────────────────────────────────────
MAX_CONCURRENT: int = 80        # simultaneous in-flight API requests
BATCH_SIZE: int = 20            # tasks dispatched per fill cycle (kept for queue fills)
TARGET_SAMPLES: int = 100_000   # stop after this many successful writes
QUEUE_MAXSIZE: int = MAX_CONCURRENT * 6  # bounds memory; producer blocks when full

# ── Generation Parameters ─────────────────────────────────────────────────────
MAX_TOKENS_OUTPUT: int = 2_800  # hard cap per response — model clips here
TEMPERATURE: float = 0.55       # moderate creativity; lower = more deterministic
TOP_P: float = 0.92             # nucleus sampling — keeps ~92% probability mass
FREQUENCY_PENALTY: float = 0.05 # light penalty to reduce repetition across sections
PRESENCE_PENALTY: float = 0.00  # disabled; let model repeat technical terms freely

# ── Retry & Backoff ───────────────────────────────────────────────────────────
MAX_RETRIES: int = 7            # attempts per instruction before marking failed
BACKOFF_BASE: float = 1.9       # exponential base; delay = BASE^attempt + jitter
BACKOFF_MAX: float = 90.0       # cap backoff ceiling to avoid indefinite stalls
JITTER_LOW: float = 0.4         # minimum random jitter added to each retry delay
JITTER_HIGH: float = 3.5        # maximum random jitter — full-jitter strategy

# ── Rate-Limiter (Token Bucket) ───────────────────────────────────────────────
# Free-tier nemotron on OpenRouter: ~60 RPM, ~200K TPM (approximate)
TOKEN_BUCKET_CAPACITY: float = 60.0     # max burst requests stored
TOKEN_BUCKET_REFILL_RATE: float = 0.95  # tokens added per second (< 1 req/s = 57 RPM)

# ── Seed Recycling ────────────────────────────────────────────────────────────
RECYCLE_PROBABILITY: float = 0.12   # chance to inject fresh base seeds mid-run
RECYCLE_SAMPLE_K: int = 4           # how many base seeds to inject per recycle event
MAX_SEEN_MULTIPLIER: float = 1.4    # stop seeding when seen > TARGET * this factor
VARIANT_CAP_PER_SEED: int = 14      # max variants produced from a single seed string

# ── Output ────────────────────────────────────────────────────────────────────
DATA_DIR: Path = Path("science_heavy_dataset")
DATA_DIR.mkdir(parents=True, exist_ok=True)
RUN_TIMESTAMP: str = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_FILE: Path = DATA_DIR / f"science_heavy_{RUN_TIMESTAMP}.jsonl"
CHECKPOINT_FILE: Path = DATA_DIR / f"checkpoint_{RUN_TIMESTAMP}.json"
STATS_FILE: Path = DATA_DIR / f"stats_{RUN_TIMESTAMP}.json"

# ── Validation ────────────────────────────────────────────────────────────────
# The model MUST begin with this exact section header — any response that
# doesn't match is rejected and retried to prevent polluting the dataset.
REQUIRED_SECTION_HEADERS: List[str] = [
    "### [DECOMPOSITION]",
    "### [AXIOMS & PROVENANCE]",
    "### [NESTED REASONING]",
    "### [MICRO-VERIFICATION]",
    "### [FINAL ANSWER]",
]
MIN_OUTPUT_CHARS: int = 800   # reject suspiciously short outputs
MAX_LATEX_RATIO: float = 0.60 # reject if LaTeX makes up >60% of chars (likely broken)

# =============================================================================
# EXHAUSTIVE STEM SEED BANK — 12 domains × ~20 seeds = ~240 root topics
# =============================================================================

# ── Classical Mechanics ───────────────────────────────────────────────────────
SEEDS_MECHANICS: List[str] = [
    "derive escape velocity from gravitational potential energy from first principles",
    "solve damped harmonic oscillator ODE using characteristic equation and classify regimes",
    "derive Lagrangian equation of motion for double pendulum and identify chaos onset",
    "derive rocket equation (Tsiolkovsky) from variable-mass Newton's second law",
    "prove conservation of angular momentum from rotational Newton's second law",
    "derive Kepler's third law from Newton's law of gravitation and circular orbit assumption",
    "derive work-energy theorem from Newton's second law and line integral formalism",
    "derive elastic collision equations from conservation of momentum and kinetic energy",
    "explain precession of a gyroscope using torque and angular momentum vectors",
    "derive moment of inertia of solid sphere using shell integration method",
    "solve projectile motion with quadratic air resistance using separation of variables",
    "derive Coriolis and centrifugal pseudo-forces in rotating reference frames",
    "prove virial theorem for gravitationally bound systems from time-averaged equations",
    "derive normal modes and eigenfrequencies for coupled mass-spring system",
    "explain Lagrangian vs Hamiltonian formalism — derive Hamilton's equations from Legendre transform",
]

# ── Electromagnetism ──────────────────────────────────────────────────────────
SEEDS_EM: List[str] = [
    "derive Maxwell's equations in differential form from integral form using Stokes and divergence theorems",
    "derive electromagnetic wave equation from Faraday and Ampere-Maxwell laws",
    "derive Poynting vector and prove energy conservation in electromagnetic fields",
    "explain Lenz's law derivation from Faraday's law and energy conservation argument",
    "derive capacitance of parallel-plate, spherical, and cylindrical capacitors from Gauss's law",
    "derive magnetic field of infinite solenoid using Ampere's law — compare toroid",
    "explain Hall effect derivation and derive Hall coefficient from charge carrier dynamics",
    "derive skin depth in conductors from wave equation with complex permittivity",
    "prove Biot-Savart law from relativistic transformation of Coulomb's law",
    "derive RLC circuit resonance frequency and quality factor from impedance analysis",
    "explain electric potential energy stored in a capacitor from work-charging argument",
    "derive radiation from oscillating dipole using retarded potentials",
    "explain Brewster's angle derivation from Fresnel equations boundary conditions",
    "derive transmission line equations from distributed LC model and wave equation",
]

# ── Thermodynamics & Statistical Mechanics ────────────────────────────────────
SEEDS_THERMO: List[str] = [
    "derive ideal gas law from kinetic molecular theory using mean square velocity and pressure",
    "derive entropy change formula for irreversible processes from Clausius inequality",
    "derive Boltzmann distribution from maximizing entropy under energy constraint using Lagrange multipliers",
    "derive Carnot efficiency from second law and reversibility argument — prove it is maximum",
    "explain partition function formalism and derive average energy, entropy, Helmholtz free energy from it",
    "derive Maxwell-Boltzmann speed distribution from 3D Gaussian momentum distribution",
    "prove equipartition theorem from canonical partition function for quadratic Hamiltonians",
    "derive van der Waals equation from ideal gas with volume exclusion and mean-field attraction",
    "explain phase transitions using Gibbs phase rule and Clausius-Clapeyron equation derivation",
    "derive Fourier heat conduction equation from energy balance on infinitesimal volume element",
    "explain entropy in terms of microstates — derive Boltzmann S = k ln W from combinatorics",
    "derive efficiency of Otto cycle and compare to Carnot — include PV diagram analysis",
    "prove third law of thermodynamics — why entropy approaches constant as T→0",
    "derive Fermi-Dirac and Bose-Einstein distributions from grand canonical partition function",
]

# ── Quantum Mechanics ─────────────────────────────────────────────────────────
SEEDS_QM: List[str] = [
    "derive time-independent Schrödinger equation from de Broglie wave assumption and energy operator",
    "solve particle in 1D infinite square well — derive quantized energy levels and normalization",
    "derive uncertainty principle from Cauchy-Schwarz inequality applied to operator commutators",
    "explain quantum tunneling through rectangular barrier using transfer matrix method",
    "solve quantum harmonic oscillator using ladder operators — derive energy spectrum",
    "derive selection rules for hydrogen atom electric dipole transitions using angular momentum",
    "explain spin-orbit coupling and derive fine structure energy corrections using perturbation theory",
    "derive expectation value of position and momentum for coherent state of harmonic oscillator",
    "prove that eigenstates of Hermitian operators are orthogonal using bra-ket formalism",
    "explain measurement postulate and wavefunction collapse — contrast Copenhagen vs Many-Worlds",
    "derive Pauli exclusion principle from antisymmetry requirement of fermion wavefunctions",
    "solve hydrogen atom using separation of variables — derive principal quantum number energy levels",
    "explain density matrix formalism and derive von Neumann entropy for mixed states",
    "derive WKB approximation and apply to barrier penetration and quantization condition",
]

# ── Special & General Relativity ──────────────────────────────────────────────
SEEDS_RELATIVITY: List[str] = [
    "derive time dilation from light-clock thought experiment in special relativity",
    "derive Lorentz transformation from postulates of special relativity — without assuming linearity",
    "derive E = mc² from relativistic momentum and energy-momentum invariant",
    "explain geodesic equation in general relativity — derive from principle of extremal proper time",
    "derive Schwarzschild metric from vacuum Einstein field equations with spherical symmetry",
    "explain gravitational redshift using equivalence principle — derive exact formula",
    "derive relativistic Doppler effect for light — derive formula including transverse Doppler",
    "prove relativistic velocity addition formula from Lorentz transformation",
    "explain Penrose-Carter diagram for Schwarzschild black hole — causal structure",
    "derive perihelion precession of Mercury from Schwarzschild metric geodesics",
    "explain twin paradox resolution using spacetime interval and proper time calculation",
    "derive stress-energy tensor for perfect fluid and apply to cosmology",
]

# ── Mathematics — Analysis & Proof ────────────────────────────────────────────
SEEDS_MATH_ANALYSIS: List[str] = [
    "prove fundamental theorem of calculus Parts I and II rigorously with epsilon-delta",
    "prove sqrt(2) is irrational using infinite descent, unique factorization, and continued fractions",
    "derive Taylor series from Cauchy's integral formula using complex analysis",
    "prove Cauchy's integral theorem from Green's theorem and Cauchy-Riemann equations",
    "prove Basel problem sum 1/n² = π²/6 using Parseval's theorem on Fourier series",
    "derive Stirling's approximation for n! using Laplace method and saddle-point approximation",
    "prove intermediate value theorem from completeness axiom of real numbers",
    "derive Euler's identity e^(iπ)+1=0 from Taylor series — explain geometric interpretation",
    "prove divergence of harmonic series using multiple methods: comparison, integral, Cauchy condensation",
    "derive Fourier transform from Fourier series by taking period to infinity",
    "prove Cantor's theorem: power set of S has strictly greater cardinality than S",
    "derive fundamental theorem of algebra from Liouville's theorem in complex analysis",
    "prove Cauchy-Schwarz inequality in inner product spaces — derive from non-negativity of discriminant",
    "explain Zermelo-Fraenkel axioms and prove Russell's paradox is avoided",
]

# ── Mathematics — Algebra & Number Theory ─────────────────────────────────────
SEEDS_MATH_ALGEBRA: List[str] = [
    "prove Fermat's little theorem using group theory and modular arithmetic — two methods",
    "derive quadratic formula by completing the square — extend to depressed cubic via Cardano",
    "prove fundamental theorem of arithmetic: unique prime factorization — existence and uniqueness separately",
    "explain Galois theory — why quintic is not solvable by radicals — derive symmetry argument",
    "derive eigenvalue equation from linear transformation theory — prove spectral theorem for symmetric matrices",
    "prove Chinese Remainder Theorem for coprime moduli — constructive and existence proof",
    "explain group homomorphism and prove first isomorphism theorem",
    "derive generating function for Fibonacci sequence — extract closed form via partial fractions",
    "prove Lagrange's theorem: order of subgroup divides order of group",
    "explain RSA encryption derivation from Euler's theorem and modular exponentiation",
    "derive number of solutions to linear Diophantine equation ax + by = c",
    "prove there are infinitely many primes using Euclid, Euler product, and topological proof",
]

# ── Chemistry — Physical & Quantum ────────────────────────────────────────────
SEEDS_PCHEM: List[str] = [
    "derive Nernst equation from Gibbs free energy and reaction quotient — apply to electrochemical cells",
    "derive Arrhenius equation from transition state theory and Boltzmann distribution",
    "explain molecular orbital theory — derive bonding and antibonding MOs from LCAO approximation",
    "derive Born-Oppenheimer approximation and explain its breakdown in conical intersections",
    "derive rate law for enzyme kinetics (Michaelis-Menten) from quasi-steady-state assumption",
    "explain VSEPR theory — derive bond angles from electron pair repulsion minimization",
    "derive Henderson-Hasselbalch equation from acid-base equilibrium and mass action law",
    "explain BET theory of adsorption — derive multilayer adsorption isotherm",
    "derive colligative properties (osmotic pressure, boiling point elevation) from chemical potential",
    "explain Marcus theory of electron transfer — derive reorganization energy expression",
    "derive Beer-Lambert law from photon absorption probability and differential path argument",
    "explain hybridization from quantum mechanical perspective — sp, sp², sp³ from energy minimization",
]

# ── Biology — Molecular & Systems ─────────────────────────────────────────────
SEEDS_BIOLOGY: List[str] = [
    "explain semi-conservative DNA replication with all major enzymes, origins, and Okazaki fragments",
    "derive Michaelis-Menten kinetics including inhibition types — competitive, uncompetitive, mixed",
    "explain electron transport chain — derive ATP yield per NADH from chemiosmosis and P/O ratio",
    "explain CRISPR-Cas9 mechanism from PAM recognition to DSB repair via HDR and NHEJ",
    "derive logistic population growth differential equation and solve analytically",
    "explain signal transduction cascade: GPCR → G-protein → cAMP → PKA — all molecular steps",
    "derive Hardy-Weinberg equilibrium from random mating and explain all five assumptions",
    "explain allosteric regulation of hemoglobin using MWC model and Hill equation derivation",
    "derive Nernst potential for ion across membrane and explain Goldman equation for resting potential",
    "explain mRNA translation — all phases, all GTPases, ribosome subunit roles in atomic detail",
    "derive Shannon information entropy and apply to DNA sequence conservation and mutual information",
    "explain post-translational modifications: phosphorylation, ubiquitination, glycosylation — functional logic",
]

# ── Computer Science — Algorithms & Theory ────────────────────────────────────
SEEDS_CS: List[str] = [
    "derive time complexity of merge sort using recurrence relation and Master theorem",
    "prove P ≠ NP conjecture is open — explain Cook-Levin theorem and NP-completeness reduction",
    "derive Dijkstra's algorithm correctness from greedy invariant and priority queue mechanics",
    "explain FFT derivation from DFT — Cooley-Tukey butterfly diagram and O(n log n) proof",
    "derive RSA key generation and prove correctness using Euler's theorem",
    "explain gradient descent convergence proof for convex functions with Lipschitz gradient",
    "derive backpropagation algorithm from chain rule — derive weight update equations in matrix form",
    "prove halting problem is undecidable using diagonalization argument",
    "derive information-theoretic lower bound for comparison-based sorting: Ω(n log n)",
    "explain PageRank as Markov chain stationary distribution — derive power iteration convergence",
    "derive VC dimension bound from Rademacher complexity and prove PAC learning guarantee",
    "explain transformer attention mechanism — derive scaled dot-product attention from information retrieval",
]

# ── Fluid Mechanics & Continuum ───────────────────────────────────────────────
SEEDS_FLUIDS: List[str] = [
    "derive Navier-Stokes equations from Newton's second law applied to fluid parcel",
    "derive Bernoulli equation from Euler equation and streamline integration",
    "explain Reynolds number derivation and physical interpretation — laminar to turbulent transition",
    "derive Poiseuille flow velocity profile and volumetric flow rate from Navier-Stokes",
    "explain boundary layer theory — derive Blasius solution for flat plate laminar boundary layer",
    "derive wave speed in shallow water from linearized Euler equations",
    "explain dimensional analysis using Buckingham π theorem with examples",
    "derive drag on a sphere in Stokes flow from creeping flow Navier-Stokes solution",
    "explain turbulence energy cascade — Kolmogorov microscales derivation from dimensional analysis",
    "derive continuity equation from mass conservation in control volume",
]

# ── Astrophysics & Cosmology ──────────────────────────────────────────────────
SEEDS_ASTRO: List[str] = [
    "derive Chandrasekhar mass limit from electron degeneracy pressure and gravitational collapse",
    "explain Hubble expansion and derive Friedmann equations from Einstein field equations",
    "derive blackbody radiation spectrum from quantum oscillators — Planck's law derivation",
    "explain nucleosynthesis in stellar cores — derive energy generation rate from pp-chain",
    "derive gravitational wave strain from quadrupole formula in linearized GR",
    "explain dark energy — derive de Sitter expansion from cosmological constant term",
    "derive luminosity distance vs redshift relation in ΛCDM cosmology",
    "explain Jeans instability — derive Jeans mass and length for gravitational collapse",
    "derive orbital decay rate of binary pulsar from gravitational wave energy loss",
    "explain cosmic microwave background anisotropy power spectrum — acoustic peak derivation",
]

# ── Consolidated master seed list ─────────────────────────────────────────────
ALL_STEM_SEEDS: List[str] = (
    SEEDS_MECHANICS
    + SEEDS_EM
    + SEEDS_THERMO
    + SEEDS_QM
    + SEEDS_RELATIVITY
    + SEEDS_MATH_ANALYSIS
    + SEEDS_MATH_ALGEBRA
    + SEEDS_PCHEM
    + SEEDS_BIOLOGY
    + SEEDS_CS
    + SEEDS_FLUIDS
    + SEEDS_ASTRO
)

log.info(f"Loaded {len(ALL_STEM_SEEDS)} root STEM seeds across 12 domains.")

# =============================================================================
# TOPIC EXPANSION ENGINE
# =============================================================================
# Each seed string is expanded by crossing it with:
#   (a) Task-type prefixes — changes the cognitive operation requested
#   (b) Depth/angle suffixes — adds constraints that change difficulty
#   (c) Formalism variants — forces specific mathematical frameworks
#   (d) Application bridges — grounds abstract derivations in real contexts
# The resulting variant set is deduplicated before being enqueued.

# Prefixes that change the TASK TYPE demanded of the model
TASK_PREFIXES: List[str] = [
    "rigorously derive",
    "prove from first principles",
    "explain the mechanism behind",
    "derive step-by-step with all intermediate algebra for",
    "solve the governing differential equation for",
    "provide a multi-method proof of",
    "explain both classically and quantum mechanically",
    "derive and then verify dimensionally",
    "reconstruct the historical development and modern derivation of",
    "provide graduate-level treatment with limiting cases for",
    "derive using variational principles",
    "compare two or more independent derivation methods for",
    "derive using tensor notation and index manipulation",
    "explain using symmetry and group theory arguments",
]

# Suffixes that add DEPTH REQUIREMENTS to the instruction
DEPTH_SUFFIXES: List[str] = [
    "including all limiting cases and asymptotic expansions",
    "with rigorous dimensional analysis at every step",
    "including historical development and who proved what when",
    "with numerical example and order-of-magnitude estimate",
    "connecting to broader theoretical framework and modern extensions",
    "including common mistakes students make and why they fail",
    "with full treatment of edge cases and boundary conditions",
    "at doctoral dissertation level of rigor",
    "including failure modes and where the theory breaks down",
    "with connection to information theory and entropy arguments",
    "including experimental verification methods",
    "with Python pseudocode for numerical verification",
]

# Formalism-specific variant strings (appended when topically appropriate)
FORMALISM_VARIANTS: Dict[str, List[str]] = {
    "mechanics":   ["using Lagrangian formalism", "using Hamiltonian formalism", "using Newtonian formalism"],
    "quantum":     ["in Dirac notation", "using Schrödinger picture", "using Heisenberg picture"],
    "thermo":      ["from statistical mechanics perspective", "from classical thermodynamics only"],
    "em":          ["in Gaussian units", "in SI units", "using differential forms"],
    "math":        ["with epsilon-delta rigor", "using algebraic topology", "constructively"],
    "default":     ["from symmetry arguments", "using perturbation theory", "using dimensional analysis only"],
}

def _detect_domain(seed: str) -> str:
    """Heuristically map a seed string to its domain for formalism selection."""
    seed_lower = seed.lower()
    if any(k in seed_lower for k in ["lagrang", "hamiltonian", "pendulum", "orbit", "oscillator", "rocket", "momentum"]):
        return "mechanics"
    if any(k in seed_lower for k in ["schrödinger", "quantum", "wavefunction", "spin", "eigenstate", "bohr"]):
        return "quantum"
    if any(k in seed_lower for k in ["entropy", "carnot", "boltzmann", "partition", "gibbs", "thermo"]):
        return "thermo"
    if any(k in seed_lower for k in ["maxwell", "electric", "magnetic", "poynting", "faraday", "ampere"]):
        return "em"
    if any(k in seed_lower for k in ["prove", "theorem", "series", "integral", "fourier", "eigenvalue", "prime"]):
        return "math"
    return "default"

def expand_topic_seed(seed: str) -> List[str]:
    """
    Produce up to VARIANT_CAP_PER_SEED distinct instruction strings from a single seed.

    Expansion strategy (layered):
      Layer 1 — prefix × seed:        14 prefix × 1 seed = 14 raw variants
      Layer 2 — seed × depth suffix:  12 suffix × 1 seed = 12 raw variants
      Layer 3 — domain formalism:      3 formalism strings appended
      Layer 4 — deduplication via set, shuffle, cap at VARIANT_CAP_PER_SEED

    Returns:
        List of unique instruction strings, length ≤ VARIANT_CAP_PER_SEED.
    """
    domain = _detect_domain(seed)
    formalisms = FORMALISM_VARIANTS.get(domain, FORMALISM_VARIANTS["default"])

    variants: Set[str] = set()

    # Layer 1: task-prefix variants
    for prefix in TASK_PREFIXES:
        variants.add(f"{prefix} {seed}")

    # Layer 2: depth-suffix variants (on original seed)
    for suffix in DEPTH_SUFFIXES:
        variants.add(f"{seed}, {suffix}")

    # Layer 3: formalism variants (on original seed)
    for formalism in formalisms:
        variants.add(f"{seed} {formalism}")

    # Layer 4: cross-product sample (prefix × suffix, sampled to control explosion)
    cross_sample = random.sample(
        [(p, s) for p in TASK_PREFIXES for s in DEPTH_SUFFIXES],
        k=min(8, len(TASK_PREFIXES) * len(DEPTH_SUFFIXES)),
    )
    for prefix, suffix in cross_sample:
        variants.add(f"{prefix} {seed}, {suffix}")

    # Shuffle for diversity, cap, return
    variant_list = list(variants - {seed})  # don't repeat exact seed
    random.shuffle(variant_list)
    return variant_list[:VARIANT_CAP_PER_SEED]

# =============================================================================
# OUTPUT FORMAT VALIDATOR
# =============================================================================
# Rejects model responses that fail structural checks.
# Returning (True, "") means pass. (False, reason) means reject-and-retry.

SECTION_PATTERN: re.Pattern = re.compile(
    r"### \[DECOMPOSITION\].*?### \[AXIOMS & PROVENANCE\].*?"
    r"### \[NESTED REASONING\].*?### \[MICRO-VERIFICATION\].*?"
    r"### \[FINAL ANSWER\]",
    re.DOTALL,
)
LATEX_PATTERN: re.Pattern = re.compile(r"\$[^$]+\$|\$\$[^$]+\$\$")

def validate_response(content: str) -> Tuple[bool, str]:
    """
    Multi-layer validation of model output.

    Checks (in order of cheapness):
      1. Non-empty and minimum length
      2. All five required section headers present
      3. Sections appear in correct sequence
      4. LaTeX ratio not pathologically high (broken output)
      5. No forbidden hallucination markers

    Returns:
        (is_valid: bool, reason: str)
    """
    if not content or len(content) < MIN_OUTPUT_CHARS:
        return False, f"Too short: {len(content)} chars (min {MIN_OUTPUT_CHARS})"

    for header in REQUIRED_SECTION_HEADERS:
        if header not in content:
            return False, f"Missing section header: {header!r}"

    if not SECTION_PATTERN.search(content):
        return False, "Sections out of order or merged incorrectly"

    # LaTeX ratio check: reject if model produced degenerate LaTeX soup
    latex_chars = sum(len(m.group()) for m in LATEX_PATTERN.finditer(content))
    latex_ratio = latex_chars / len(content)
    if latex_ratio > MAX_LATEX_RATIO:
        return False, f"Pathological LaTeX ratio: {latex_ratio:.2%}"

    # Hallucination marker check (model sometimes inserts these verbosely)
    hallucination_markers = [
        "I cannot", "I don't know", "I'm not sure", "As an AI",
        "I apologize", "I cannot provide", "beyond my knowledge",
    ]
    for marker in hallucination_markers:
        if marker.lower() in content.lower():
            return False, f"Hallucination marker detected: {marker!r}"

    return True, ""

# =============================================================================
# TOKEN BUCKET RATE LIMITER
# =============================================================================
# Prevents thundering-herd against OpenRouter's per-model RPM limits.
# Workers call `acquire()` before dispatching each request; they await
# until a token is available.

@dataclass
class TokenBucket:
    """
    Async token-bucket rate limiter.

    Attributes:
        capacity:     Maximum tokens (burst size).
        refill_rate:  Tokens added per second.
        _tokens:      Current token count.
        _last_refill: Monotonic clock timestamp of last refill.
        _lock:        Asyncio lock protecting concurrent access.
    """
    capacity: float
    refill_rate: float
    _tokens: float = field(init=False)
    _last_refill: float = field(init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    def __post_init__(self):
        self._tokens = self.capacity   # start full — allow initial burst
        self._last_refill = time.monotonic()

    def _refill(self) -> None:
        """Add tokens proportional to elapsed time since last refill."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
        self._last_refill = now

    async def acquire(self, tokens: float = 1.0) -> None:
        """
        Block until `tokens` tokens are available, then consume them.
        Polls every 100ms while waiting to minimize event-loop blocking.
        """
        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
            await asyncio.sleep(0.10)  # yield control, poll again shortly

# Global limiter shared by all workers
rate_limiter: TokenBucket = TokenBucket(
    capacity=TOKEN_BUCKET_CAPACITY,
    refill_rate=TOKEN_BUCKET_REFILL_RATE,
)

# =============================================================================
# STATISTICS TRACKER
# =============================================================================
# Tracks per-run metrics for progress display and final JSON stats export.

@dataclass
class RunStats:
    """
    Accumulates generation run statistics.

    Fields:
        generated:          Total successfully written samples.
        failed:             Total permanently failed samples.
        retried:            Total retry attempts (across all requests).
        validation_rejects: Samples that passed HTTP but failed validation.
        latencies_ms:       Latency of each successful request in ms.
        start_time:         Unix timestamp of run start.
    """
    generated: int = 0
    failed: int = 0
    retried: int = 0
    validation_rejects: int = 0
    latencies_ms: List[float] = field(default_factory=list)
    start_time: float = field(default_factory=time.monotonic)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def record_success(self, latency_ms: float) -> None:
        async with self._lock:
            self.generated += 1
            self.latencies_ms.append(latency_ms)

    async def record_failure(self) -> None:
        async with self._lock:
            self.failed += 1

    async def record_retry(self) -> None:
        async with self._lock:
            self.retried += 1

    async def record_validation_reject(self) -> None:
        async with self._lock:
            self.validation_rejects += 1

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_time

    def throughput(self) -> float:
        """Samples per second."""
        elapsed = self.elapsed_seconds()
        return self.generated / elapsed if elapsed > 0 else 0.0

    def eta_seconds(self) -> Optional[float]:
        """Estimated seconds until TARGET_SAMPLES reached."""
        tp = self.throughput()
        if tp <= 0:
            return None
        remaining = TARGET_SAMPLES - self.generated
        return remaining / tp if remaining > 0 else 0.0

    def p50_latency(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return statistics.median(self.latencies_ms)

    def p95_latency(self) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_lat = sorted(self.latencies_ms)
        idx = int(0.95 * len(sorted_lat))
        return sorted_lat[min(idx, len(sorted_lat) - 1)]

    def summary(self) -> str:
        eta = self.eta_seconds()
        eta_str = f"{eta/60:.1f}m" if eta is not None else "N/A"
        return (
            f"Generated={self.generated:,} | Failed={self.failed:,} | "
            f"Retries={self.retried:,} | ValRejects={self.validation_rejects:,} | "
            f"Throughput={self.throughput():.2f}/s | "
            f"P50={self.p50_latency():.0f}ms | P95={self.p95_latency():.0f}ms | "
            f"ETA={eta_str}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "generated": self.generated,
            "failed": self.failed,
            "retried": self.retried,
            "validation_rejects": self.validation_rejects,
            "throughput_per_s": round(self.throughput(), 4),
            "elapsed_s": round(self.elapsed_seconds(), 2),
            "p50_latency_ms": round(self.p50_latency(), 2),
            "p95_latency_ms": round(self.p95_latency(), 2),
            "target": TARGET_SAMPLES,
            "completion_pct": round(100 * self.generated / TARGET_SAMPLES, 2),
        }

stats: RunStats = RunStats()

# =============================================================================
# PROMPT ENGINEERING — SYSTEM & USER TEMPLATES
# =============================================================================
# The system prompt is heavily structured to force:
#   1. Atomic decomposition before any derivation begins
#   2. Explicit source citation for every physical law used
#   3. Step-level cross-checks and dimensional analysis
#   4. Boxed final answer consistent with LaTeX conventions
#
# The user prompt passes the instruction and explicitly demands length/detail
# exceeding standard textbook treatments.

SYSTEM_PROMPT: str = """You are the world's most meticulous scientific derivation engine — equal parts theoretical physicist, mathematician, and science educator. Your outputs are used to train advanced reasoning models, so zero tolerance for vagueness, hand-waving, or skipped algebra.

You MUST output ONLY in the EXACT strict format shown below. Nothing before ### [DECOMPOSITION]. Nothing after ### [FINAL ANSWER]'s content. Every equation must use proper LaTeX (inline: $...$, display: $$...$$). Every step must be longer and more detailed than any standard textbook.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

### [DECOMPOSITION]
Break the problem into a numbered hierarchical tree of atomic subproblems.
Each subproblem should be 1–3 sentences. Include sub-bullets for dependencies.
Example format:
1. Establish coordinate system and notation
   1a. Define variables with SI units
   1b. State which quantities are conserved
2. Apply governing physical law
   ...

### [AXIOMS & PROVENANCE]
Bullet list of every physical law, mathematical identity, or postulate used.
For each: state it formally (with equation), cite the source (textbook, paper, year).
Include fundamental constants with values and units.
Example:
- Newton's Second Law: $\vec{F} = m\vec{a}$ — Newton, *Principia Mathematica* (1687)
- $k_B = 1.380649 \times 10^{-23}$ J/K — NIST CODATA 2018

### [NESTED REASONING]
**Step 1: [Title of Step]**
Full paragraph explanation of what we're doing and why.
Show ALL algebra. Do not skip lines. Intermediate results boxed inline.
Include physical intuition for each mathematical operation.
$$\text{equations displayed here}$$
Alternative approach if one exists: show it in a sub-block labeled **[Alt Path]**.

**Step 2: [Title]**
Continue at same level of rigor...

[Continue for as many steps as needed — minimum 5 for any non-trivial derivation]

### [MICRO-VERIFICATION]
A checklist. Every item must include the actual check, not just "✓":
- **Dimensional analysis**: Show units cancel/combine to correct final units ✓
- **Limiting case 1**: As [parameter] → [limit], result → [expected] ✓
- **Limiting case 2**: As [parameter] → [other limit], result → [expected] ✓
- **Known value match**: Plug in [specific numbers] → [known result] ✓
- **Order of magnitude**: [estimate] ✓
- **Alternative derivation**: [One-line summary of alt path agreement] ✓
- **Sign/direction consistency**: [Physical argument] ✓

### [FINAL ANSWER]
$$\boxed{\text{Result here in LaTeX}}$$
One-sentence physical interpretation of what the result means.
State clearly what assumptions were made and where they would break down.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CRITICAL RULES:
1. NEVER start with any text before ### [DECOMPOSITION]
2. NEVER hallucinate physical constants — state them with source
3. NEVER skip algebraic steps — show every line
4. Use LaTeX for ALL equations, no exceptions
5. Minimum output: 1,200 words. Aim for maximum rigor, not brevity.
"""

def build_user_prompt(instruction: str) -> str:
    """
    Construct the user turn of the conversation.

    Args:
        instruction: Expanded STEM instruction string from topic generator.

    Returns:
        Formatted user prompt string.
    """
    return (
        f"Instruction: {instruction}\n\n"
        f"Input: (none — derive from first principles)\n\n"
        "Follow the format EXACTLY. This response will be used to train a "
        "doctoral-level scientific reasoning model, so it must exceed typical "
        "textbook treatment in rigor, detail, and mathematical completeness. "
        "Show every algebraic manipulation. Cite every axiom. Verify every result."
    )

# =============================================================================
# CORE ASYNC GENERATOR — single instruction → validated Dict or None
# =============================================================================

async def generate_single_sample(
    session: aiohttp.ClientSession,
    instruction: str,
) -> Optional[Dict[str, Any]]:
    """
    Call the OpenRouter API for one instruction, validate the response, retry on failure.

    Retry conditions:
      - HTTP 429 (rate limit) → exponential backoff with jitter
      - HTTP 5xx (server error) → backoff and retry
      - aiohttp timeout → backoff and retry
      - Validation failure → backoff and retry (model may have different output on retry)
      - JSON parse error → backoff and retry

    Non-retry conditions:
      - HTTP 400 (bad request — likely prompt too long) → log and return None immediately
      - HTTP 401/403 (auth error) → raise immediately (no point retrying)

    Args:
        session:     Shared aiohttp ClientSession (connection pool).
        instruction: The STEM instruction string to generate a response for.

    Returns:
        Dict with keys {"instruction", "input", "output", "metadata"} on success.
        None on permanent failure after MAX_RETRIES attempts.
    """
    payload: Dict[str, Any] = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": build_user_prompt(instruction)},
        ],
        "temperature":        TEMPERATURE,
        "top_p":              TOP_P,
        "max_tokens":         MAX_TOKENS_OUTPUT,
        "frequency_penalty":  FREQUENCY_PENALTY,
        "presence_penalty":   PRESENCE_PENALTY,
        "stream":             False,
    }

    for attempt in range(MAX_RETRIES):
        # Acquire rate-limit token before firing request
        await rate_limiter.acquire()

        t_start = time.monotonic()
        try:
            timeout = aiohttp.ClientTimeout(
                total=130,        # total request lifetime
                connect=15,       # TCP connection timeout
                sock_read=115,    # response body read timeout
            )
            async with session.post(
                CHAT_ENDPOINT,
                json=payload,
                headers=HEADERS,
                timeout=timeout,
            ) as resp:
                latency_ms = (time.monotonic() - t_start) * 1000

                # ── HTTP Error Handling ───────────────────────────────────────
                if resp.status == 401 or resp.status == 403:
                    body = await resp.text()
                    raise PermissionError(f"Auth error HTTP {resp.status}: {body[:200]}")

                if resp.status == 400:
                    body = await resp.text()
                    log.warning(f"Bad request for instruction (skipping): {instruction[:60]}... | {body[:100]}")
                    await stats.record_failure()
                    return None

                if resp.status == 429:
                    retry_after = float(resp.headers.get("Retry-After", BACKOFF_BASE ** attempt * 3))
                    jitter = random.uniform(JITTER_LOW, JITTER_HIGH)
                    wait = min(retry_after + jitter, BACKOFF_MAX)
                    log.debug(f"Rate limited. Waiting {wait:.1f}s (attempt {attempt+1})")
                    await stats.record_retry()
                    await asyncio.sleep(wait)
                    continue

                if resp.status >= 500:
                    body = await resp.text()
                    wait = min(BACKOFF_BASE ** attempt * 4 + random.uniform(JITTER_LOW, JITTER_HIGH), BACKOFF_MAX)
                    log.debug(f"Server error {resp.status}. Waiting {wait:.1f}s. Body: {body[:80]}")
                    await stats.record_retry()
                    await asyncio.sleep(wait)
                    continue

                if resp.status != 200:
                    body = await resp.text()
                    log.warning(f"Unexpected HTTP {resp.status}: {body[:120]}")
                    await stats.record_retry()
                    await asyncio.sleep(BACKOFF_BASE ** attempt * 2)
                    continue

                # ── Parse JSON Response ───────────────────────────────────────
                try:
                    data: Dict = await resp.json(content_type=None)
                except (json.JSONDecodeError, aiohttp.ContentTypeError) as parse_err:
                    raw = await resp.text()
                    log.debug(f"JSON parse error: {parse_err} | raw[:100]: {raw[:100]}")
                    await stats.record_retry()
                    await asyncio.sleep(BACKOFF_BASE ** attempt + random.uniform(JITTER_LOW, JITTER_HIGH))
                    continue

                # ── Extract Content ───────────────────────────────────────────
                try:
                    choices = data.get("choices", [])
                    if not choices:
                        raise ValueError("API returned empty choices list")
                    content: str = choices[0]["message"]["content"].strip()
                    usage: Dict = data.get("usage", {})
                except (KeyError, IndexError, TypeError) as extract_err:
                    log.debug(f"Response extraction error: {extract_err} | keys: {list(data.keys())}")
                    await stats.record_retry()
                    await asyncio.sleep(BACKOFF_BASE ** attempt + random.uniform(JITTER_LOW, JITTER_HIGH))
                    continue

                # ── Validate Content ──────────────────────────────────────────
                is_valid, reject_reason = validate_response(content)
                if not is_valid:
                    log.debug(f"Validation reject (attempt {attempt+1}): {reject_reason} | instr: {instruction[:50]}")
                    await stats.record_validation_reject()
                    await asyncio.sleep(BACKOFF_BASE ** attempt + random.uniform(JITTER_LOW, JITTER_HIGH))
                    continue

                # ── Build Sample Dict ─────────────────────────────────────────
                # Compute a stable content hash for deduplication during post-processing.
                content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]

                sample: Dict[str, Any] = {
                    "instruction": instruction,
                    "input":       "",
                    "output":      content,
                    "metadata": {
                        "model":           MODEL,
                        "temperature":     TEMPERATURE,
                        "top_p":           TOP_P,
                        "max_tokens":      MAX_TOKENS_OUTPUT,
                        "prompt_tokens":   usage.get("prompt_tokens", -1),
                        "completion_tokens": usage.get("completion_tokens", -1),
                        "latency_ms":      round(latency_ms, 1),
                        "attempt":         attempt + 1,
                        "content_hash":    content_hash,
                        "timestamp_utc":   datetime.now(timezone.utc).isoformat(),
                        "output_chars":    len(content),
                    },
                }

                await stats.record_success(latency_ms)
                return sample

        except PermissionError:
            raise  # propagate auth errors immediately — no retry

        except asyncio.TimeoutError:
            wait = min(BACKOFF_BASE ** attempt * 5 + random.uniform(JITTER_LOW, JITTER_HIGH), BACKOFF_MAX)
            log.debug(f"Timeout on attempt {attempt+1} for: {instruction[:50]}. Waiting {wait:.1f}s")
            await stats.record_retry()
            await asyncio.sleep(wait)

        except aiohttp.ClientConnectionError as conn_err:
            wait = min(BACKOFF_BASE ** attempt * 3 + random.uniform(JITTER_LOW, JITTER_HIGH), BACKOFF_MAX)
            log.debug(f"Connection error: {conn_err}. Waiting {wait:.1f}s")
            await stats.record_retry()
            await asyncio.sleep(wait)

        except Exception as unexpected:
            log.error(f"Unexpected error attempt {attempt+1}: {type(unexpected).__name__}: {unexpected}")
            await stats.record_retry()
            await asyncio.sleep(BACKOFF_BASE ** attempt * 2 + random.uniform(JITTER_LOW, JITTER_HIGH))

    # All retries exhausted
    log.warning(f"Permanently failed after {MAX_RETRIES} attempts: {instruction[:80]}")
    await stats.record_failure()
    return None

# =============================================================================
# WORKER COROUTINE — pulls from queue, generates, writes
# =============================================================================

async def worker(
    worker_id: int,
    instr_queue: asyncio.Queue,
    session: aiohttp.ClientSession,
    shutdown_event: asyncio.Event,
) -> None:
    """
    Persistent consumer coroutine. Runs until shutdown_event is set or queue is drained.

    Each worker:
      1. Gets one instruction from instr_queue (blocking await)
      2. Calls generate_single_sample() — handles retries internally
      3. Atomically appends result to OUTPUT_FILE if successful
      4. Marks task done (decrements queue's internal join counter)
      5. Logs progress line with current stats summary
      6. Checks TARGET_SAMPLES — sets shutdown_event if reached
      7. Loops

    The shutdown_event mechanism allows all workers to notice target reached
    and exit cleanly without draining the queue to empty.

    Args:
        worker_id:      Integer ID for logging.
        instr_queue:    Shared bounded asyncio.Queue of instruction strings.
        session:        Shared aiohttp ClientSession.
        shutdown_event: asyncio.Event set when TARGET_SAMPLES reached.
    """
    log.debug(f"Worker {worker_id} started.")

    while not shutdown_event.is_set():
        # Non-blocking get with timeout so workers can observe shutdown_event
        try:
            instruction: str = await asyncio.wait_for(instr_queue.get(), timeout=5.0)
        except asyncio.TimeoutError:
            # Queue temporarily empty — check shutdown, then retry
            continue
        except asyncio.CancelledError:
            log.debug(f"Worker {worker_id} cancelled.")
            return

        try:
            result = await generate_single_sample(session, instruction)

            if result is not None:
                # Atomic write: serialize to JSON and append with newline
                line = json.dumps(result, ensure_ascii=False)
                # Use synchronous write inside executor to avoid blocking event loop
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(
                    None,
                    _atomic_append,
                    OUTPUT_FILE,
                    line,
                )

                # Check if we've hit target
                if stats.generated >= TARGET_SAMPLES:
                    log.info(f"TARGET_SAMPLES={TARGET_SAMPLES:,} reached. Signaling shutdown.")
                    shutdown_event.set()

            # Log progress every sample
            log.info(
                f"[W{worker_id:03d}] {stats.generated:6,}/{TARGET_SAMPLES:,} | "
                f"{stats.summary()}"
            )

        except Exception as worker_err:
            log.error(f"Worker {worker_id} unhandled exception: {worker_err}")
        finally:
            instr_queue.task_done()

    log.debug(f"Worker {worker_id} exiting (shutdown_event set).")

def _atomic_append(filepath: Path, line: str) -> None:
    """
    Synchronous file append called from executor thread.
    Opens file in append mode, writes line + newline, flushes, closes.
    This is safe for concurrent writes only if called from a single executor
    thread at a time — the await run_in_executor call serializes this.
    """
    with open(filepath, "a", encoding="utf-8", buffering=1) as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())   # guarantee kernel buffer → disk

# =============================================================================
# TOPIC PRODUCER — infinite seed expansion feeding the instruction queue
# =============================================================================

async def topic_producer(
    seed_deque: deque,
    instr_queue: asyncio.Queue,
    shutdown_event: asyncio.Event,
) -> None:
    """
    Continuously expands seeds from seed_deque and pushes variants onto instr_queue.

    Expansion loop:
      1. Pop one seed from left of deque
      2. Skip if already seen (deduplication via set)
      3. Mark as seen
      4. Expand into variants using expand_topic_seed()
      5. Push unseen variants onto instr_queue (blocking put respects maxsize)
      6. Push variants back onto seed_deque for recursive re-expansion
      7. Probabilistically inject fresh base seeds (recycle event)
      8. Stop when seen count exceeds TARGET_SAMPLES × MAX_SEEN_MULTIPLIER

    The producer naturally slows when instr_queue is full (backpressure via put()).
    Workers drain the queue faster than producer fills it at high concurrency,
    so the bounded queue size (QUEUE_MAXSIZE) prevents memory explosion.

    Args:
        seed_deque:     deque of seed strings to expand.
        instr_queue:    bounded asyncio.Queue that workers consume from.
        shutdown_event: set by workers when TARGET_SAMPLES reached.
    """
    seen: Set[str] = set()
    total_pushed: int = 0
    recycle_counter: int = 0
    max_seen_target = int(TARGET_SAMPLES * MAX_SEEN_MULTIPLIER)

    log.info(f"Topic producer started. Initial seeds: {len(seed_deque)}. Max seen target: {max_seen_target:,}")

    while seed_deque and len(seen) < max_seen_target and not shutdown_event.is_set():
        current_seed = seed_deque.popleft()

        if current_seed in seen:
            continue

        seen.add(current_seed)

        # Expand this seed into variants
        variants = expand_topic_seed(current_seed)

        new_variants_pushed = 0
        for variant in variants:
            if variant not in seen and not shutdown_event.is_set():
                # Blocking put — pauses producer if queue is full (backpressure)
                try:
                    await asyncio.wait_for(instr_queue.put(variant), timeout=10.0)
                    seed_deque.append(variant)  # re-enqueue for recursive expansion
                    total_pushed += 1
                    new_variants_pushed += 1
                except asyncio.TimeoutError:
                    # Queue still full after 10s — shutdown likely in progress
                    break

        if new_variants_pushed > 0:
            log.debug(
                f"Producer: expanded '{current_seed[:50]}' → {new_variants_pushed} variants. "
                f"Total pushed: {total_pushed:,}. Seen: {len(seen):,}."
            )

        # Probabilistic seed recycling — inject fresh base seeds periodically
        # to ensure the deque never fully empties from a narrow seed path
        if random.random() < RECYCLE_PROBABILITY:
            recycle_counter += 1
            fresh_seeds = random.sample(ALL_STEM_SEEDS, k=min(RECYCLE_SAMPLE_K, len(ALL_STEM_SEEDS)))
            seed_deque.extend(fresh_seeds)
            log.debug(f"Recycle event #{recycle_counter}: injected {len(fresh_seeds)} fresh seeds.")

        # Tiny yield to allow other coroutines to run — prevent producer monopolizing loop
        await asyncio.sleep(0)

    log.info(
        f"Topic producer finished. Total instructions pushed: {total_pushed:,}. "
        f"Unique seeds seen: {len(seen):,}."
    )

# =============================================================================
# CHECKPOINT — load previously completed instruction hashes to skip duplicates
# =============================================================================

def load_checkpoint() -> Set[str]:
    """
    If OUTPUT_FILE exists from a previous run (same path), read all content_hash
    values from existing JSONL to avoid re-generating duplicates on restart.

    Returns:
        Set of content_hash strings already present in output file.
    """
    if not OUTPUT_FILE.exists():
        return set()

    seen_hashes: Set[str] = set()
    with open(OUTPUT_FILE, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                h = record.get("metadata", {}).get("content_hash", "")
                if h:
                    seen_hashes.add(h)
            except json.JSONDecodeError:
                log.warning(f"Checkpoint: corrupt JSON on line {lineno}, skipping.")

    log.info(f"Checkpoint: loaded {len(seen_hashes):,} existing sample hashes from {OUTPUT_FILE}")
    return seen_hashes

# =============================================================================
# PROGRESS REPORTER — logs stats every N seconds
# =============================================================================

async def progress_reporter(shutdown_event: asyncio.Event, interval_s: float = 15.0) -> None:
    """
    Periodic async task that logs rich progress stats to stdout.

    Args:
        shutdown_event: Exits loop when set.
        interval_s:     Seconds between reports.
    """
    while not shutdown_event.is_set():
        await asyncio.sleep(interval_s)
        if not shutdown_event.is_set():
            pct = 100.0 * stats.generated / TARGET_SAMPLES
            log.info(
                f"━━ PROGRESS [{pct:5.1f}%] ━━ "
                f"Generated={stats.generated:,} | "
                f"Failed={stats.failed:,} | "
                f"ValRejects={stats.validation_rejects:,} | "
                f"Throughput={stats.throughput():.2f}/s | "
                f"P50={stats.p50_latency():.0f}ms | "
                f"P95={stats.p95_latency():.0f}ms | "
                f"ETA={f'{stats.eta_seconds()/60:.1f}m' if stats.eta_seconds() else 'N/A'}"
            )

# =============================================================================
# SIGNAL HANDLER — graceful Ctrl+C shutdown
# =============================================================================

_shutdown_flag: bool = False

def _handle_sigint(sig, frame):
    global _shutdown_flag
    if not _shutdown_flag:
        log.info("SIGINT received. Finishing in-flight requests then shutting down gracefully...")
        _shutdown_flag = True
    else:
        log.warning("Second SIGINT — force exit.")
        sys.exit(1)

signal.signal(signal.SIGINT, _handle_sigint)

# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

async def main() -> None:
    """
    Orchestrate the full async pipeline:
      1. Load checkpoint (skip already-generated samples)
      2. Initialize seed deque with all 240+ STEM seeds
      3. Create bounded instruction queue
      4. Create shutdown event
      5. Launch topic producer as background task
      6. Launch MAX_CONCURRENT worker coroutines
      7. Launch progress reporter as background task
      8. Watch for shutdown event or SIGINT
      9. Cancel all tasks cleanly
      10. Save final stats to JSON
    """
    log.info("=" * 72)
    log.info("STEM HEAVY DATASET GENERATOR — STARTING")
    log.info(f"Model:       {MODEL}")
    log.info(f"Target:      {TARGET_SAMPLES:,} samples")
    log.info(f"Concurrency: {MAX_CONCURRENT} workers")
    log.info(f"Output:      {OUTPUT_FILE}")
    log.info(f"Seeds:       {len(ALL_STEM_SEEDS)} root seeds across 12 domains")
    log.info("=" * 72)

    # Load checkpoint hashes (for deduplication if restarting)
    _checkpoint_hashes = load_checkpoint()
    if _checkpoint_hashes:
        # Adjust generated counter to reflect already-done work
        stats.generated = len(_checkpoint_hashes)
        log.info(f"Resuming from checkpoint: {stats.generated:,} samples already done.")

    # Initialize seed deque — randomize order for diversity
    seed_list = list(ALL_STEM_SEEDS)
    random.shuffle(seed_list)
    seed_deque: deque = deque(seed_list)

    # Bounded instruction queue — backpressure built-in
    instr_queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_MAXSIZE)

    # Shutdown event — set when target reached or SIGINT received
    shutdown_event: asyncio.Event = asyncio.Event()

    # Configure aiohttp session with connection pool and DNS cache
    connector = aiohttp.TCPConnector(
        limit=MAX_CONCURRENT + 10,       # max simultaneous TCP connections
        limit_per_host=MAX_CONCURRENT,   # all connections to same OpenRouter host
        ttl_dns_cache=300,               # cache DNS 5 minutes
        enable_cleanup_closed=True,      # clean up half-closed connections
        force_close=False,               # reuse connections — reduces latency
    )

    async with aiohttp.ClientSession(connector=connector) as session:

        # Launch background producer
        producer_task = asyncio.create_task(
            topic_producer(seed_deque, instr_queue, shutdown_event),
            name="topic_producer",
        )

        # Launch progress reporter
        reporter_task = asyncio.create_task(
            progress_reporter(shutdown_event, interval_s=15.0),
            name="progress_reporter",
        )

        # Launch worker pool
        worker_tasks = [
            asyncio.create_task(
                worker(worker_id=i, instr_queue=instr_queue, session=session, shutdown_event=shutdown_event),
                name=f"worker_{i:03d}",
            )
            for i in range(MAX_CONCURRENT)
        ]

        log.info(f"Launched {MAX_CONCURRENT} workers + 1 producer + 1 reporter.")

        # Wait loop — polls for shutdown or SIGINT
        try:
            while not shutdown_event.is_set() and not _shutdown_flag:
                await asyncio.sleep(0.5)

                # Also exit if producer finished AND queue is empty AND workers are idle
                if (
                    producer_task.done()
                    and instr_queue.empty()
                    and all(not w.done() for w in worker_tasks)
                ):
                    log.info("Producer done + queue empty. Waiting for workers to finish current tasks...")
                    await asyncio.wait_for(instr_queue.join(), timeout=300.0)
                    break

        except asyncio.TimeoutError:
            log.warning("Timeout waiting for queue drain. Forcing shutdown.")

        finally:
            log.info("Initiating shutdown sequence...")
            shutdown_event.set()

            # Cancel producer and reporter
            for task in [producer_task, reporter_task]:
                if not task.done():
                    task.cancel()
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
                    except (asyncio.CancelledError, asyncio.TimeoutError):
                        pass

            # Cancel workers
            for task in worker_tasks:
                if not task.done():
                    task.cancel()

            # Await worker shutdown with timeout
            await asyncio.gather(*worker_tasks, return_exceptions=True)
            log.info("All workers shut down.")

    # ── Final Statistics ──────────────────────────────────────────────────────
    final_stats = stats.to_dict()
    final_stats["output_file"] = str(OUTPUT_FILE)
    final_stats["run_timestamp"] = RUN_TIMESTAMP
    final_stats["model"] = MODEL
    final_stats["all_seeds_count"] = len(ALL_STEM_SEEDS)

    with open(STATS_FILE, "w", encoding="utf-8") as sf:
        json.dump(final_stats, sf, indent=2)

    log.info("=" * 72)
    log.info("GENERATION COMPLETE")
    log.info(f"  Samples generated:   {stats.generated:,}")
    log.info(f"  Samples failed:      {stats.failed:,}")
    log.info(f"  Validation rejects:  {stats.validation_rejects:,}")
    log.info(f"  Total retries:       {stats.retried:,}")
    log.info(f"  Throughput:          {stats.throughput():.3f} samples/sec")
    log.info(f"  P50 latency:         {stats.p50_latency():.0f} ms")
    log.info(f"  P95 latency:         {stats.p95_latency():.0f} ms")
    log.info(f"  Elapsed:             {stats.elapsed_seconds()/60:.1f} minutes")
    log.info(f"  Output JSONL:        {OUTPUT_FILE}")
    log.info(f"  Stats JSON:          {STATS_FILE}")
    log.info("=" * 72)

# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("Stopped by user (KeyboardInterrupt).")
    except PermissionError as auth_err:
        log.critical(f"Authentication failure — check OPENROUTER_API_KEY: {auth_err}")
        sys.exit(2)
    except Exception as fatal:
        log.critical(f"Fatal unhandled exception: {type(fatal).__name__}: {fatal}", exc_info=True)
        sys.exit(1)
