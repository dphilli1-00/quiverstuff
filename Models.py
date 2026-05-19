# -*- coding: utf-8 -*-
# 
# Pytorch model objects and wrappers.
# All model classes inherit from nn.Module, which contain several important methods:
# cpu() and cuda(device=None)
# half() and float() to set training precision
# parameters(recurse=True)
# train(mode=True) and eval() to set model mode
# state_dict() to retrieve the model state, as for torch.save(model.state_dict(), PATH)

import torch.nn as nn
import fastai

class AE3Level(nn.Module):
    '''A 3-level autoencoder with equivalent encoder/decoder sizes. On initialization, you
    need to pass a list of layer sizes for your data input and the 3 levels of the encoder
    (it will reverse the list to construct the decoder). 
    
    The input data, projection to the final embedding, and projection to the reconstructed 
    output are linear. All other layers have a nonlinearity. The nonlinearity can be set during 
    initialization with the "nonlinearity" argument. 
    '''
    def __init__(self, layerSizes = [521, 50, 25, 8], nonlinearity='swish'):
        '''Initialize the autoencoder model. 
        
        A pandas data frame is recommended for trainX, since it allows the class to remember
        column names for the "toPandas" method. Otherwise, the "toPandas" reconstruction will
        use general feature names like "feature_1" etc unless an xCols is also passed.
        
        Args:
            layerSizes (list): the dimensions of the model. Must be a list of integers. The first
                value must match axis=1 of your training data (# columns). Default is [521, 50, 25, 8].
            nonlinearity (str): the nonlinearity used for the activation functions. Supported 
                values are 'swish', 'mish', 'relu', 'selu', and 'tanh'. Note the lower case.
                Default is swish.'''
        super().__init__()
        # Model
        self.encoder_input_layer = nn.Linear(
            in_features=layerSizes[0], out_features=layerSizes[1]
        )
        self.encoder_hidden_layer = nn.Linear(
            in_features=layerSizes[1], out_features=layerSizes[2]
        )
        self.encoder_code_layer = nn.Linear(
            in_features=layerSizes[2], out_features=layerSizes[3]
        )
        
        self.decoder_code_layer = nn.Linear(
            in_features=layerSizes[3], out_features=layerSizes[2]
        )
        self.decoder_hidden_layer = nn.Linear(
            in_features=layerSizes[2], out_features=layerSizes[1]
        )
        self.decoder_output_layer = nn.Linear(
            in_features=layerSizes[1], out_features=layerSizes[0]
        )
        
        # Nonlinearity
        if nonlinearity=='swish':
            self.nonlinLayer = fastai.layers.Swish()
        if nonlinearity=='relu':
            self.nonlinLayer = torch.nn.ReLU()
        if nonlinearity=='selu':
            self.nonlinLayer = torch.nn.SELU()
        if nonlinearity=='mish':
            self.nonlinLayer = torch.nn.Mish()
        if nonlinearity=='tanh':
            self.nonlinLayer = torch.nn.Tanh()

    def encode(self, x):
        'Takes an input tensor X and returns an embedding.'
        x = self.nonlinLayer( self.encoder_input_layer(x) )
        x = self.nonlinLayer( self.encoder_hidden_layer(x) )
        reducedVector = self.encoder_code_layer(x)
        return reducedVector
    
    def decode(self, x):
        'Takes an embedding X and returns a reconstruction.'
        x = self.nonlinLayer( self.decoder_code_layer( x ) ) 
        x = self.nonlinLayer( self.decoder_hidden_layer(x) )
        reconstructed = self.decoder_output_layer(x)
        return reconstructed

    def forward(self, x):
        'Encodes then decodes the input data X.'
        # Encoding
        x = self.encode( x )
        
        # Decoding
        x = self.decode(x)
        return x
    

