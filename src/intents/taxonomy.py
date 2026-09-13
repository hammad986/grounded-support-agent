"""Loads configs/intents.yaml and renders it for prompts and for labelling."""

from pathlib import Path

import yaml

CONFIG = Path("configs/intents.yaml")


class Taxonomy:
    def __init__(self, config: Path | str = CONFIG):
        data = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        self.version = data.get("version", 1)
        self.brand = data["brand"]
        self.labels: dict[str, dict] = data["labels"]
        self.order: list[str] = data["labels_in_priority_order"]
        self._validate()

    def _validate(self) -> None:
        missing = set(self.labels) - set(self.order)
        extra = set(self.order) - set(self.labels)
        if missing or extra:
            raise ValueError(
                f"intents.yaml inconsistent: only in labels={sorted(missing)}, "
                f"only in priority order={sorted(extra)}"
            )

    def __len__(self) -> int:
        return len(self.order)

    def __iter__(self):
        return iter(self.order)

    def definition(self, label: str) -> str:
        spec = self.labels[label]
        parts = [spec["description"].strip()]
        for key in ("include", "exclude"):
            if spec.get(key):
                parts.append(f"{key}: " + "; ".join(spec[key]))
        return " ".join(parts)

    def as_prompt_block(self) -> str:
        """The label list as it appears inside a labelling prompt."""
        lines = []
        for label in self.order:
            lines.append(f"- {label}: {self.definition(label)}")
        return "\n".join(lines)

    def example_map(self) -> dict[str, list[str]]:
        return {label: self.labels[label].get("examples", []) for label in self.order}


if __name__ == "__main__":
    tax = Taxonomy()
    print(f"{len(tax)} intents for {tax.brand}: {', '.join(tax)}")
