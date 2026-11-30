"""Configuration loader and schema validator."""
import os
import yaml
from typing import Any, Dict


class ConfigDict(dict):
    """Dictionary subclass enabling attribute-style dot-access."""
    def __init__(self, *args, **kwargs):
        super(ConfigDict, self).__init__(*args, **kwargs)
        for k, v in self.items():
            if isinstance(v, dict) and not isinstance(v, ConfigDict):
                self[k] = ConfigDict(v)
            elif isinstance(v, list):
                self[k] = [ConfigDict(i) if isinstance(i, dict) else i for i in v]

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"Configuration key '{key}' not found.")

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> Dict[str, Any]:
        """Convert back to raw dictionary."""
        result = {}
        for k, v in self.items():
            if isinstance(v, ConfigDict):
                result[k] = v.to_dict()
            elif isinstance(v, list):
                result[k] = [i.to_dict() if isinstance(i, ConfigDict) else i for i in v]
            else:
                result[k] = v
        return result


def load_config(config_path: str = "configs/config.yaml") -> ConfigDict:
    """Load YAML configuration file into a ConfigDict.

    Args:
        config_path: Path to YAML configuration.

    Returns:
        ConfigDict containing parsed settings.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r") as f:
        data = yaml.safe_load(f)

    return ConfigDict(data or {})


def save_config(config: ConfigDict, save_path: str) -> None:
    """Save ConfigDict to YAML.

    Args:
        config: Configuration object.
        save_path: Output YAML path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    with open(save_path, "w") as f:
        yaml.safe_dump(config.to_dict(), f, default_flow_style=False, sort_keys=False)
