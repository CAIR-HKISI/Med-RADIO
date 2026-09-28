import yaml

from util import instantiate_from_config


model = instantiate_from_config(yaml.safe_load(open('ae_256d512r50edm2.yaml', 'r')))
print(model)

