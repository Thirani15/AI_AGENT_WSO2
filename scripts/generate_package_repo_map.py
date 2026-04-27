from __future__ import annotations

import argparse
import json
from pathlib import Path

PACKAGE_OVERRIDES: dict[str, str] = {
    "org.wso2.carbon.apimgt": "wso2/carbon-apimgt",
    "org.wso2.carbon.identity": "wso2/carbon-identity-framework",
    "org.wso2.carbon.identity.application": "wso2/carbon-identity-framework",
    "org.wso2.carbon.identity.tenant.mgt": "wso2/carbon-multitenancy",
    "org.wso2.carbon.tenant.mgt": "wso2/carbon-multitenancy",
    "org.wso2.carbon.user": "wso2/carbon-kernel",
    "org.wso2.carbon.core": "wso2/carbon-kernel",
    "org.wso2.carbon.registry": "wso2/carbon-registry",
    "org.apache.synapse": "wso2/wso2-synapse",
    "org.apache.synapse.commons": "wso2/wso2-synapse",
    "org.apache.synapse.commons.json": "wso2/wso2-synapse",
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate package->repo mapping from repo catalog")
    parser.add_argument(
        "--repo-catalog",
        default=str(root / "config" / "wso2_repo_catalog.json"),
        help="Path to the repo catalog JSON file",
    )
    parser.add_argument(
        "--output",
        default=str(root / "config" / "package_repo_map.json"),
        help="Path to write generated package mapping JSON",
    )
    return parser.parse_args()


def load_catalog(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Repository catalog JSON must be an array")

    return [item.strip() for item in data if isinstance(item, str) and item.startswith("wso2/")]


def add_if_absent(mapping: dict[str, str], prefix: str, slug: str) -> None:
    normalized_prefix = prefix.strip()
    if not normalized_prefix or normalized_prefix in mapping:
        return
    mapping[normalized_prefix] = slug


def build_mapping(repo_catalog: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}

    for slug in repo_catalog:
        repo_name = slug.split("/", maxsplit=1)[1].lower()
        normalized = repo_name.replace("-", ".")

        add_if_absent(mapping, f"org.wso2.{normalized}", slug)

        if repo_name.startswith("carbon-"):
            suffix = repo_name[len("carbon-") :].replace("-", ".")
            add_if_absent(mapping, f"org.wso2.carbon.{suffix}", slug)
        elif repo_name.startswith("identity-"):
            suffix = repo_name[len("identity-") :].replace("-", ".")
            add_if_absent(mapping, f"org.wso2.identity.{suffix}", slug)
            add_if_absent(mapping, f"org.wso2.carbon.identity.{suffix}", slug)
        elif repo_name.startswith("product-"):
            suffix = repo_name[len("product-") :].replace("-", ".")
            add_if_absent(mapping, f"org.wso2.product.{suffix}", slug)
        elif repo_name.startswith("wso2-"):
            suffix = repo_name[len("wso2-") :].replace("-", ".")
            add_if_absent(mapping, f"org.wso2.{suffix}", slug)

        if "apim" in repo_name or "api-manager" in repo_name:
            add_if_absent(mapping, "org.wso2.carbon.apimgt", slug)

        if "micro-integrator" in repo_name:
            add_if_absent(mapping, "org.wso2.micro.integrator", slug)

        if "synapse" in repo_name:
            add_if_absent(mapping, "org.apache.synapse", slug)
            add_if_absent(mapping, "org.apache.synapse.commons", slug)

    mapping.update(PACKAGE_OVERRIDES)

    return dict(sorted(mapping.items(), key=lambda item: item[0]))


def main() -> None:
    args = parse_args()
    repo_catalog_path = Path(args.repo_catalog).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    repo_catalog = load_catalog(repo_catalog_path)
    mapping = build_mapping(repo_catalog)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(mapping, file, indent=2)
        file.write("\n")

    print(f"Generated {len(mapping)} package mappings -> {output_path}")


if __name__ == "__main__":
    main()
