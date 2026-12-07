# Lettuce Growth Vision

Python tools for selecting greenhouse images, measuring projected leaf area and combining repeated observations into growth analyses. Additional scripts connect image measurements with lighting, cost and harvest data.

## Getting started

Python and the dependencies listed in requirements.txt. Some analysis scripts additionally need scientific/statistical packages listed in their imports. Supply your own images, pot mapping and experimental metadata.

Run from the repository root:

```sh
python -m pip install -r requirements.txt
python estimate_leaf_area.py --help
```

## Project structure

The root contains image selection, leaf-area estimation, data preparation and analysis entry points. `config_example.yaml` illustrates camera/pot configuration.

## Configuration

Supply images, pot mapping and experiment metadata locally. Start with `config_example.yaml` and the command-line help for each analysis. Match cultivar assignments and gap-filled curves to the actual experimental records.
