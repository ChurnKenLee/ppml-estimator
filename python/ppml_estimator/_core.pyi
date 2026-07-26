from os import PathLike

class PreparedData:
    def __init__(
        self,
        num_groups: int,
        num_components: int,
        num_signatures: int,
        num_group_signature_pairs: int,
        num_component_signature_pairs: int,
        group_offsets: bytes,
        component_indices: bytes,
        exposure: bytes,
        outcomes: bytes,
        weights: bytes,
        offsets: bytes,
        row_offsets: bytes,
        feature_indices: bytes,
        feature_values: bytes,
        feature_orders: bytes,
        parent_offsets: bytes,
        parents: bytes,
        predictor_clip: float = 15.0,
    ) -> None: ...
    @property
    def fingerprint(self) -> str: ...
    @property
    def dimensions_json(self) -> str: ...

class NativeFit:
    @property
    def coefficients(self) -> bytes: ...
    @property
    def predictions(self) -> bytes: ...
    @property
    def membership_predictions(self) -> bytes: ...
    @property
    def objective_history(self) -> bytes: ...
    @property
    def report_json(self) -> str: ...

class NativePrediction:
    @property
    def groups(self) -> bytes: ...
    @property
    def memberships(self) -> bytes: ...

class NativeMeta:
    @property
    def report_json(self) -> str: ...

class NativeDiagnostics:
    @property
    def objective(self) -> float: ...
    @property
    def gradient(self) -> bytes: ...
    @property
    def hvp(self) -> bytes: ...

def fit(
    data: PreparedData,
    l1: bytes,
    l2: bytes,
    config_json: str,
    initial: bytes | None = None,
    checkpoint_path: str | PathLike[str] | None = None,
    checkpoint_every: int = 0,
    resume: bool = False,
) -> NativeFit: ...
def predict(
    data: PreparedData,
    coefficients: bytes,
    precision: str,
    device_selector: str | None = None,
) -> NativePrediction: ...
def evaluate_alo(
    data: PreparedData,
    coefficients: bytes,
    l2: bytes,
    precision: str,
    config_json: str,
) -> NativeMeta: ...
def diagnostics(
    data: PreparedData,
    coefficients: bytes,
    l1: bytes,
    l2: bytes,
    vector: bytes,
    precision: str,
    hessian: str,
    device_selector: str | None = None,
) -> NativeDiagnostics: ...
def available_devices() -> str: ...
def preflight_device(selector: str | None = None, hardware_only: bool = False) -> str: ...

__version__: str
