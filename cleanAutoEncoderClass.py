# -*- coding: utf-8 -*-
"""
Created on Tue May 26 16:05:42 2020

@author: Nate
"""

#%% Imports
import os
os.chdir("E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev")
from DFP_devReference import prepareData, efaRotatedTest, getProjections, plotClustermap, plotAccuracy
os.chdir('C:/Users/Nate/Documents/MATLAB/Analysis/Python Functions/AdvAnalytics_pypack')
import qstate_ml as qs
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
import shutil
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.autograd import Variable
from sklearn import metrics, preprocessing

#%% Options
configFile = dict()
configFile['exp_name'] = 'aeDeep'
configFile['checkpointDir'] = "E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev/Autoencoder/checkpoints/deep50_30_15_2"
configFile['mode'] = 'train'
configFile['cuda']  = torch.cuda.is_available()
configFile['gpu_device'] = 0
configFile['seed'] = 500
configFile['batch_size_train'] = 64
configFile['batch_size_test'] = 10000
configFile['max_epoch'] = 1000
configFile['learning_rate'] = 0.1
configFile['momentum'] = 0.6
configFile['weight_decay'] = 0
configFile['pin_memory'] = True
configFile['input_shape'] = 612
configFile['2Dplot'] = True
configFile['sparseLoss'] = False

#%% Base classes
class BaseAgent:
    """
    This base class will contain the base functions to be overloaded by any agent you will implement.
    """

    def __init__(self, config):
        self.config = config
        #self.logger = logging.getLogger("Agent")

    def load_checkpoint(self, file_name="checkpoint.pth.tar"):
        """
        Latest checkpoint loader
        :param file_name: name of the checkpoint file
        :return:
        """
        raise NotImplementedError

    def save_checkpoint(self, file_name="checkpoint.pth.tar", is_best=0):
        """
        Checkpoint saver
        :param file_name: name of the checkpoint file
        :param is_best: boolean flag to indicate whether current checkpoint's metric is the best so far
        :return:
        """
        raise NotImplementedError

    def run(self):
        """
        The main operator
        :return:
        """
        raise NotImplementedError

    def train(self):
        """
        Main training loop
        :return:
        """
        raise NotImplementedError

    def train_one_epoch(self):
        """
        One epoch of training
        :return:
        """
        raise NotImplementedError

    def validate(self):
        """
        One cycle of model validation
        :return:
        """
        raise NotImplementedError

    def finalize(self):
        """
        Finalizes all the operations of the 2 Main classes of the process, the operator and the data loader
        :return:
        """
        raise NotImplementedError

#%% Extra definitions
def swish(x):
    return x * torch.sigmoid(x)
        
#%% Model Class
class AutoEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder_input_layer = nn.Linear(
            in_features=config["input_shape"], out_features=50
        )
        self.encoder_hidden_layer = nn.Linear(
            in_features=50, out_features=25
        )
        self.encoder_code_layer = nn.Linear(
            in_features=25, out_features=2
        )
        
        self.decoder_code_layer = nn.Linear(
            in_features=2, out_features=25
        )
        self.decoder_hidden_layer = nn.Linear(
            in_features=25, out_features=50
        )
        self.decoder_output_layer = nn.Linear(
            in_features=50, out_features=config["input_shape"]
        )

    def forward(self, features):
        # Encoding
        x = swish( self.encoder_input_layer(features) )
        x = swish( self.encoder_hidden_layer(x) )
        reducedVector = self.encoder_code_layer(x)
        
        # Decoding
        x = swish( self.decoder_code_layer(reducedVector) )
        x = swish( self.decoder_hidden_layer(x) )
        reconstructed = self.decoder_output_layer(x)
        return reconstructed
    
    def encode(self, features):
        x = swish( self.encoder_input_layer(features) )
        x = swish( self.encoder_hidden_layer(x) )
        reducedVector = self.encoder_code_layer(x)
        return reducedVector
    
class AutoEncoderDeep(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder_input_layer = nn.Linear(
            in_features=config["input_shape"], out_features=50
        )
        self.encoder_hidden_layer1 = nn.Linear(
            in_features=50, out_features=30
        )
        self.encoder_hidden_layer2 = nn.Linear(
            in_features=30, out_features=15
        )
        self.encoder_code_layer = nn.Linear(
            in_features=15, out_features=2
        )
        
        self.decoder_code_layer = nn.Linear(
            in_features=2, out_features=15
        )
        self.decoder_hidden_layer1 = nn.Linear(
            in_features=15, out_features=30
        )
        self.decoder_hidden_layer2 = nn.Linear(
            in_features=30, out_features=50
        )
        self.decoder_output_layer = nn.Linear(
            in_features=50, out_features=config["input_shape"]
        )

    def forward(self, features):
        # Encoding
        x = swish( self.encoder_input_layer(features) )
        x = swish( self.encoder_hidden_layer1(x) )
        x = swish( self.encoder_hidden_layer2(x) )
        reducedVector = self.encoder_code_layer(x)
        
        # Decoding
        x = swish( self.decoder_code_layer(reducedVector) )
        x = swish( self.decoder_hidden_layer1(x) )
        x = swish( self.decoder_hidden_layer2(x) )
        reconstructed = self.decoder_output_layer(x)
        return reconstructed
    
    def encode(self, features):
        x = swish( self.encoder_input_layer(features) )
        x = swish( self.encoder_hidden_layer1(x) )
        x = swish( self.encoder_hidden_layer2(x) )
        reducedVector = self.encoder_code_layer(x)
        return reducedVector
    
#%% Loader Class
class AEDataLoader:
    def __init__(self, config):
        self.config = config
        
    def loadTrain(self, trainX):
        trainSet = TensorDataset(torch.from_numpy(trainX).type(torch.FloatTensor))
        self.train_loader = DataLoader(trainSet, batch_size=self.config['batch_size_train'], shuffle=True, 
           collate_fn=None, drop_last=True, pin_memory=configFile['pin_memory'], timeout=0)
        self.train_loaderStatic = DataLoader(trainSet, batch_size=self.config['batch_size_test'], shuffle=False, 
           collate_fn=None, pin_memory=configFile['pin_memory'], timeout=0)
        
        self.train_iterations = len(self.train_loader)
        self.train_static_iterations = len(self.train_loaderStatic)

    def loadTest(self, testX):
        testSet = TensorDataset(torch.from_numpy(testX).type(torch.FloatTensor))
        self.test_loader = DataLoader(testSet, batch_size=self.config['batch_size_test'], shuffle=False, 
           collate_fn=None, pin_memory=configFile['pin_memory'], timeout=0)
        self.test_iterations = len(self.test_loader)
        
    def doDataPreprocessing( self, trainDF, testDF, xCols ):
        trainX, trainY, testX, testY = prepareData( trainDF, testDF, xCols )
        self.loadTrain( trainX )    
        self.loadTest( testX )
        self.xCols = xCols
        self.trainDF = trainDF
        self.testDF = testDF

#%% Agent Class
class AutoEncoderAgent(BaseAgent):
    def __init__(self, config):
        super().__init__(config)
        # Create an instance from the Model
        self.model = AutoEncoderDeep(self.config)
        # Create an instance from the data loader
        self.data_loader = AEDataLoader(self.config)
        # Create instance from the loss
        self.loss = nn.MSELoss()
        # Create instance from the optimizer
        self.optimizer = torch.optim.SGD(self.model.parameters(),
                                         lr=self.config['learning_rate'],
                                         momentum=float(self.config['momentum']),
                                         weight_decay=self.config['weight_decay'],
                                         nesterov=True)
        # initialize my counters
        self.current_epoch = 0
        self.current_iteration = 0
        self.best_valid_acc = 9999
        self.epochTrainLoss = np.array([])
        self.batchTrainLosses = np.array([])
        self.epochTestLoss = np.array([])
        # Check is cuda is available or not
        self.is_cuda = torch.cuda.is_available()
        # Construct the flag and make sure that cuda is available
        self.cuda = self.is_cuda & self.config['cuda']

        if self.cuda:
            self.device = torch.device("cuda")
            torch.cuda.manual_seed_all(self.config['seed'])
            torch.cuda.set_device(self.config['gpu_device'])
            #self.logger.info("Operation will be on *****GPU-CUDA***** ")
            #print_cuda_statistics()
        else:
            self.device = torch.device("cpu")
            torch.manual_seed(self.config.seed)
            #self.logger.info("Operation will be on *****CPU***** ")
        
        if self.config['sparseLoss']:
            self.l1Loss = nn.L1Loss(reduction='sum')

        self.model = self.model.to(self.device)
        self.loss = self.loss.to(self.device)
        # Model Loading from the latest checkpoint if not found start from scratch.
        # self.load_checkpoint(self.config.checkpoint_file)
        # Tensorboard Writer
        #self.summary_writer = SummaryWriter(log_dir=self.config.summary_dir, comment='CondenseNet')

    def save_checkpoint(self, filename='checkpoint.pth.tar', is_best=0):
        """
        Saving the latest checkpoint of the training
        :param filename: filename which will contain the state
        :param is_best: flag is it is the best model
        :return:
        """
        state = {
            'epoch': self.current_epoch,
            'iteration': self.current_iteration,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'best_valid_acc': self.best_valid_acc,
            'epochTrainLoss': self.epochTrainLoss,
            'batchTrainLosses': self.batchTrainLosses,
            'epochTestLoss': self.epochTestLoss,
        }
        # Save the state
        torch.save(state, self.config['checkpointDir'] + '/' + filename)
        # If it is the best copy it to another file 'model_best.pth.tar'
        if is_best:
            shutil.copyfile(self.config['checkpointDir'] + '/' + filename,
                            self.config['checkpointDir'] + '/' + 'model_best.pth.tar')

    def load_checkpoint(self, filename='checkpoint.pth.tar'):
        filename = self.config['checkpointDir'] + '/' + filename
        try:
            #self.logger.info("Loading checkpoint '{}'".format(filename))
            checkpoint = torch.load(filename)

            self.current_epoch = checkpoint['epoch']
            self.current_iteration = checkpoint['iteration']
            self.model.load_state_dict(checkpoint['state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.best_valid_acc = checkpoint['best_valid_acc']
            self.epochTrainLoss = checkpoint['epochTrainLoss']
            self.batchTrainLosses = checkpoint['batchTrainLosses']
            self.epochTestLoss = checkpoint['epochTestLoss']

            # self.logger.info("Checkpoint loaded successfully from '{}' at (epoch {}) at (iteration {})\n"
            #                  .format(self.config.checkpoint_dir, checkpoint['epoch'], checkpoint['iteration']))
        except OSError as e:
            print('oops')
            # self.logger.info("No checkpoint exists from '{}'. Skipping...".format(self.config.checkpoint_dir))
            # self.logger.info("**First time to train**")

    def run(self):
        """
        This function will the operator
        :return:
        """
        try:
            if self.config['mode'] == 'test':
                self.validate()
            else:
                self.train()

        except KeyboardInterrupt:
            print('pausing')
            # self.logger.info("You have entered CTRL+C.. Wait to finalize")

    def train(self):
        """
        Main training function, with per-epoch model saving
        """
        for epoch in range(self.current_epoch, self.config['max_epoch']):
            self.current_epoch = epoch
            
            if self.config['2Dplot']:
                if epoch < 50:
                    self.plotTestVsTrain()
                elif np.remainder( epoch, 10 ) == 0:
                    self.plotTestVsTrain()
            
            self.train_one_epoch()

            valid_acc = self.validate()
            is_best = valid_acc < self.best_valid_acc
            if is_best:
                self.best_valid_acc = valid_acc
            self.save_checkpoint(is_best=is_best)

    def train_one_epoch(self):
        """
        One epoch training function
        """
        # Set the model to be in training mode
        self.model.train()

        # Get training data
        trainTensor = self.data_loader.train_loader
        batchLosses = np.array([])

        current_batch = 0
        for data in trainTensor:
            if self.cuda:
                data = data[0].cuda()
            else:
                data = data[0]
                
            x, y = Variable(data), Variable(data)
            # lr = adjust_learning_rate(self.optimizer, self.current_epoch, self.config, batch=current_batch,
            #                           nBatch=self.data_loader.train_iterations)
            # model
            pred = self.model(x)
            # loss
            cur_loss = self.loss(pred, y)
            if np.isnan(float(cur_loss.item())):
                raise ValueError('Loss is nan during training...')
            if self.config['sparseLoss']:
                l1_norm = self.l1Loss(self.model.encoder_hidden_layer.weight, target=torch.zeros_like(self.model.encoder_hidden_layer.weight))*0.01
                cur_loss += l1_norm
            # optimizer
            self.optimizer.zero_grad()
            cur_loss.backward()
            self.optimizer.step()
            
            # save loss
            batchLosses = np.append( batchLosses, cur_loss.item() )

            self.current_iteration += 1
            current_batch += 1
        
        if self.current_epoch==0:
            self.batchTrainLosses = batchLosses
        else:
            self.batchTrainLosses = np.vstack((self.batchTrainLosses, batchLosses))
        self.epochTrainLoss = np.append(self.epochTrainLoss, batchLosses.mean())

        #     self.summary_writer.add_scalar("epoch/loss", epoch_loss.val, self.current_iteration)
        #     self.summary_writer.add_scalar("epoch/accuracy", top1_acc.val, self.current_iteration)

        # self.logger.info("Training at epoch-" + str(self.current_epoch) + " | " + "loss: " + str(
        #     epoch_loss.val) + "- Top1 Acc: " + str(top1_acc.val) + "- Top5 Acc: " + str(top5_acc.val))

    def validate(self):
        """
        One epoch validation
        :return:
        """

        # set the model mode
        self.model.eval()
        
        testTensor = self.data_loader.test_loader
        batchLosses = np.array([])

        for data in testTensor:
            if self.cuda:
                data = data[0].cuda()
            else:
                data = data[0]

            x, y = Variable(data), Variable(data)
            
            # model
            pred = self.model(x)
            # loss
            cur_loss = self.loss(pred, y)
            if np.isnan(float(cur_loss.item())):
                raise ValueError('Loss is nan during validation...')
                
            # save loss
            batchLosses = np.append( batchLosses, cur_loss.item() )
            
        self.epochTestLoss = np.append(self.epochTestLoss, batchLosses.mean())
        
        print('Test set: Avg. loss: {:.4f}'.format(
              batchLosses.mean()))

        # self.logger.info("Validation results at epoch-" + str(self.current_epoch) + " | " + "loss: " + str(
        #     epoch_loss.avg) + "- Top1 Acc: " + str(top1_acc.val) + "- Top5 Acc: " + str(top5_acc.val))

        return batchLosses.mean()
    
    def project(self, xTensor):
        
        # set the model mode
        self.model.eval()
        
        factorScores = np.array([])
        
        # Get projection
        for batchIdx, data in enumerate(xTensor):
            if self.cuda:
                data = data[0].to(device='cuda', non_blocking=True)
            else:
                data = data[0].to(device='cpu', non_blocking=True)
            batchFactorScores = np.mat( self.model.encode(data).cpu().detach() )
            if batchIdx==0:
                factorScores = batchFactorScores
            else:
                factorScores = np.vstack((factorScores, batchFactorScores))
            
        return factorScores
    
    def plotTestVsTrain( self, drugHighlight = '' ):
        
        # Project data
        trainfactorScores = self.project( self.data_loader.train_loaderStatic )
        testfactorScores = self.project( self.data_loader.test_loader)
        trainDF = self.data_loader.trainDF
        testDF = self.data_loader.testDF
        
        # parse
        train_results = pd.DataFrame(trainfactorScores, columns=['dim1', 'dim2'])
        train_results['target'] = trainDF.target.values
        train_results['dataUse'] = 'training'
        train_results['mechanism'] = trainDF.mechanism.values
        test_results = pd.DataFrame(testfactorScores, columns=['dim1', 'dim2'])
        test_results['target'] = testDF.target.values
        test_results['dataUse'] = 'holdout'
        test_results['mechanism'] = testDF.mechanism.values
        test_results['drug1'] = testDF.drug1.values
        
        if drugHighlight in np.unique( test_results.drug1.values ):
            test_results = test_results.loc[ test_results.drug1==drugHighlight ]
        
        overall_results = pd.concat( [train_results, test_results] )
        overall_results = overall_results.loc[~overall_results.target.isin( ['None'] ) ]
        targetColorMap = dict(zip(overall_results.target.unique(), sns.color_palette("dark", len(overall_results.target.unique()))))
        
        scatterPlot = sns.scatterplot(
            x="dim1", y="dim2",
            hue='target',
            style='mechanism',
            palette=targetColorMap,
            data=overall_results.loc[overall_results.dataUse.isin( ['training'] ) ],
            legend=False,
            alpha=0.1
        )
        sns.scatterplot(
            x="dim1", y="dim2",
            hue='target',
            style='mechanism',
            palette=targetColorMap,
            data=overall_results.loc[overall_results.dataUse.isin( ['holdout'] ) ],
            legend='full',
            alpha=0.9
        )
        scatterPlot.axes.set_xlim(left=-40, right=40)
        scatterPlot.axes.set_ylim(bottom=-40, top=40)
        scatterPlot.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.25))
        scatterPlot.set_title('Autoencoder test data projected over training: epoch ' + str(self.current_epoch))
        plt.show()
        
        
#%% Run
aemodel = AutoEncoderAgent(configFile)
aemodel.data_loader.doDataPreprocessing(trainDF, testDF, xColsNoFollow)
aemodel.run()




#%% fit
plt.plot(range(0,len(aemodel.epochTrainLoss)), aemodel.epochTrainLoss, label='Train')
plt.plot(range(0,len(aemodel.epochTestLoss)), aemodel.epochTestLoss, label='Test')
plt.legend(loc='upper right')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')

plotAccuracy( aemodel.project( aemodel.data_loader.train_loaderStatic ), 
             aemodel.project( aemodel.data_loader.test_loader ), trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='drug1', referenceModel='PCA', activeFilter=True, activeMultiplier=2, n_components=10 )

plotAccuracy( aemodel.project( aemodel.data_loader.train_loaderStatic ), 
             aemodel.project( aemodel.data_loader.test_loader ), trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='drug1', referenceModel='PCA', activeFilter=True, activeMultiplier=1.5, n_components=10 )

plotAccuracy( aemodel.project( aemodel.data_loader.train_loaderStatic ), 
             aemodel.project( aemodel.data_loader.test_loader ), trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='drug1', referenceModel='PCA', activeFilter=False, activeMultiplier=2, n_components=10 )

plotAccuracy( aemodel.project( aemodel.data_loader.train_loaderStatic ), 
             aemodel.project( aemodel.data_loader.test_loader ), trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='target', referenceModel='PCA', activeFilter=True, activeMultiplier=2, n_components=10 )

plotAccuracy( aemodel.project( aemodel.data_loader.train_loaderStatic ), 
             aemodel.project( aemodel.data_loader.test_loader ), trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='target', referenceModel='PCA', activeFilter=True, activeMultiplier=1.5, n_components=10 )

plotAccuracy( aemodel.project( aemodel.data_loader.train_loaderStatic ), 
             aemodel.project( aemodel.data_loader.test_loader ), trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='target', referenceModel='PCA', activeFilter=False, activeMultiplier=2, n_components=10 )