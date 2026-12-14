import sys

if any(x == "--request" or x.startswith("--request=") for x in sys.argv[1:]):
    from utils.quant_adapters import request_main as main
else:
    from .operator_loop import main

if __name__ == "__main__":
    main()
