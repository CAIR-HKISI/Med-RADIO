import os
import builtins
import math
import yaml
import argparse
import numpy as np
from PIL import Image

import torch
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
import torchvision.transforms as transforms

from accelerate import Accelerator

from util import instantiate_from_config
from autoencoder import load_state_dict


def get_argument_parser():
    parser = argparse.ArgumentParser(description="DCAE")

    parser.add_argument('--size', type=int, default=256, help='the height / width of the input image to network')
    parser.add_argument('--arch', type=str, default='d8x8x2048r50p2', help='architecture of autoencoder')
    parser.add_argument('--cfg', type=float, default=2.0, help='classifier free guidance strength')

    return parser


def read_image(fn):
    im = Image.open(fn)
    trans = transforms.Compose([
            transforms.Resize(256), 
            transforms.ToTensor(), 
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    return trans(im)


if __name__ == "__main__":
    # params
    parser = get_argument_parser()
    args = parser.parse_args()

    # Setup accelerator
    accelerator = Accelerator()
    device = accelerator.device

    # create models
    model = instantiate_from_config(yaml.safe_load(open('%d%s.yaml' % (args.size, args.arch), 'r'))).to(device)
    model.accelerator = accelerator

    # restore from ckpt
    model_dir = './imagenet_%d%s' % (args.size, args.arch)
    data = torch.load('%s/model.ckpt' % model_dir, map_location='cpu', weights_only=True)
    load_state_dict(model, data['ema'])

    # read images
    #im1 = read_image('./images/mnist_256_1.jpg')
    #im2 = read_image('./images/mnist_256_2.jpg')
    im1 = read_image('./images/lena.jpg')
    im2 = read_image('./images/lena.jpg')

    # encode and sample
    model.eval()
    with torch.no_grad():
        # encode 
        z1 = model.encoder(im1[None])
        z2 = model.encoder(im2[None])
        n, c, h, w = z1.shape

        # try gaussian noise
        #z1 = z1 + torch.randn_like(z1) * z1.std() * 3.0
        #z2 = z2 + torch.randn_like(z2) * z2.std() * 3.0

        # try 0/1 noise
        z1 = torch.where(torch.rand(n, 1, h, w) < 0.5, 0, z1)
        z2 = torch.where(torch.rand(n, 1, h, w) < 0.5, 0, z2)

        # decode by diff
        r1 = model.sample(z1, args.cfg).clip(-1.0, 1.0)
        r2 = model.sample(z2, args.cfg).clip(-1.0, 1.0)
        r3 = model.sample(0.5 * z1 + 0.5 * z2, args.cfg).clip(-1.0, 1.0)

        # save gt
        vutils.save_image((r1[0] + 1.0) * 0.5, 'z1.jpg')
        vutils.save_image((r2[0] + 1.0) * 0.5, 'z2.jpg')
        vutils.save_image((r3[0] + 1.0) * 0.5, 'z3.jpg')

