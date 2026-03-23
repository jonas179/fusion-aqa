import importlib


def main() -> None:
    pkgs = ["numpy", "scipy", "yaml", "tqdm", "torch"]
    for name in pkgs:
        try:
            m = importlib.import_module(name)
            version = getattr(m, "__version__", "unknown")
            print(f"[OK] {name}: {version}")
        except Exception as e:
            print(f"[MISS] {name}: {e}")


if __name__ == "__main__":
    main()

