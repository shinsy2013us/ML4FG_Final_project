import json
import os
from argparse import Namespace, ArgumentParser


def get_args():
    """
    Reads multiple JSON files and merges them into a single args dictionary.
    The config directory is passed via command-line arguments.

    Returns:
        Namespace: Consolidated args object with all configurations as attributes.
    """

    # Define command-line arguments
    parser = ArgumentParser(description="Parse configuration directory for training.")
    parser.add_argument(
        "-config_dir",
        type=str,
        required=True,
        help="Path to the directory containing configuration JSON files.",
    )
    cli_args = parser.parse_args()
    config_dir = cli_args.config_dir

    # Path to JSON files
    data_dir_path = os.path.join(config_dir, 'data_dir.json')
    train_loader_path = os.path.join(config_dir, 'train_loader.json')
    valid_loader_path = os.path.join(config_dir, 'valid_loader.json')
    model_param_path = os.path.join(config_dir, 'model_param.json')
    loss_path = os.path.join(config_dir, 'loss.json')
    train_path = os.path.join(config_dir, 'train.json')

    # Load JSON files
    with open(data_dir_path, 'r') as f:
        data_dir = json.load(f)

    with open(train_loader_path, 'r') as f:
        train_loader_param = json.load(f)

    with open(valid_loader_path, 'r') as f:
        valid_loader_param = json.load(f)

    with open(model_param_path, 'r') as f:
        model_param_config = json.load(f)

    with open(loss_path, 'r') as f:
        loss_config = json.load(f)

    with open(train_path, 'r') as f:
        train_config = json.load(f)

    # Merge all configurations into a single Namespace
    args = Namespace(
        data_dir_dict=data_dir,
        train_loader_param=train_loader_param,
        valid_loader_param=valid_loader_param,
        model_param=model_param_config,
        loss_param=loss_config,
        train_param=train_config,
    )

    return args
