import os
import yaml

import numpy as np


class MinMaxScalerV2:
    """This module takes a numpy array and scales it between the bounds given by
    feature_range". The .forward() function returns scaled data.
    The .reverse() function undoes scaling for predictions.
    Note: When using UQ, .reverse() will not properly scale standard deviations.

    Note: This class was extracted for the AI_SRF_Operations_FE project and simplified for use in this application.

    config keys:
    feature_range, axis
    """

    def __init__(self, config: dict = None, name: str = 'MinMaxScaler') -> None:
        self.module_name = name
        self.data_min = None
        self.data_max = None
        self.data_range = None

        self.config = dict(
            feature_range=(0, 1),
            axis=0,
        )
        if config is not None:
            self.config.update(config)

        assert self.config['feature_range'][1] > self.config['feature_range'][0]

    # def get_info(self):
    #     print(inspect.getdoc(self))

    def load(self, path):
        path_to_module = path  # os.path.join(path, f'{self.module_name}/')

        arg_dict = np.load(f"{path_to_module}/scalerdata.npz")
        self.data_min = arg_dict['data_min']
        self.data_max = arg_dict['data_max']
        self.data_range = arg_dict['data_range']

        path_to_config = f"{path_to_module}/config.yaml"
        with open(path_to_config, 'r') as f:
            self.config = yaml.safe_load(f)

    def forward(self, data):
        data_std = (data - self.data_min) / self.data_range
        data_scaled = data_std * (self.config['feature_range'][1] - self.config['feature_range'][0])
        data_scaled = data_scaled + self.config['feature_range'][0]
        return data_scaled

    def reverse(self, data):
        data_std = (data - self.config['feature_range'][0]) / (
                self.config['feature_range'][1] - self.config['feature_range'][0])
        data_unscaled = data_std * self.data_range + self.data_min
        return data_unscaled
