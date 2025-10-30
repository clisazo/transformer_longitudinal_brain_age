from lightning import LightningModule
from monai.networks.nets import DenseNet121
import numpy as np
import torch
import torchmetrics
import torch.nn as nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR, OneCycleLR

from utils import *
    
class TransformerTail(nn.Module):
    """
    A Transformer-based model for brain age estimation from 3D feature maps.
    The model uses a patch embedding or direct linear projection for voxel tokens
    followed by a transformer encoder and a classification head.

    Args:
        in_channels (int): Number of input channels (default: 64).
        num_tokens (int): Number of tokens (default: 1574).
        hidden_dim (int): Dimensionality of hidden layers (default: 128).
        num_heads (int): Number of attention heads in the transformer (default: 4).
        num_layers (int): Number of transformer layers (default: 2).
        dropout (float): Dropout rate (default: 0.1).
        out_dim (int): Dimensionality of the output (default: 66).
        use_patch_embedding (bool): Whether to use patch embedding (default: False).
        patch_size (int): Patch size for the patch embedding (default: 4).
    """
    
    def __init__(self, in_channels=64, num_tokens=1574, hidden_dim=128, 
                 num_heads=4, num_layers=2, dropout=0.1, out_dim=66,
                 use_patch_embedding=False, patch_size=4):
        super().__init__()

        # Configuration for patch embedding and linear projection
        self.use_patch_embedding = use_patch_embedding
        self.hidden_dim = hidden_dim

        # Patch embedding layer if enabled (3D convolution with stride == patch_size)
        if use_patch_embedding:
            self.patch_embed = nn.Conv3d(
                in_channels, hidden_dim, 
                kernel_size=patch_size, stride=patch_size
            )
        else:
            # Linear projection for flattened voxels
            self.input_proj = nn.Linear(in_channels, hidden_dim)

        # Learnable [CLS] token for attention mechanism
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # Positional embedding for tokens
        self.register_parameter("pos_embedding", nn.Parameter(torch.randn(1, num_tokens, hidden_dim)))

        # Transformer encoder configuration
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads, 
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True  # Ensure batch is the first dimension
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Final classification head to predict the output (e.g., brain age)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),  # Normalization before classification
            nn.Linear(hidden_dim, out_dim)  # Linear transformation to the output dimension
        )

    def forward(self, x):
        """
        Forward pass through the model.
        
        Args:
            x (Tensor): Input feature map of shape [B, C, H, W, D], where:
                - B: Batch size
                - C: Number of input channels
                - H, W, D: Dimensions of the input feature map

        Returns:
            Tensor: Log-probabilities of the output class, shape [B, out_dim]
        """
        B, C, H, W, D = x.shape

        # If using patch embedding, apply 3D convolution and flatten
        if self.use_patch_embedding:
            # Apply patch embedding (3D convolution)
            x = self.patch_embed(x)

            # Flatten the 3D output into tokens: [B, hidden_dim, H', W', D'] -> [B, N, hidden_dim]
            B, C, H, W, D = x.shape
            N = H * W * D
            x = x.view(B, C, N).permute(0, 2, 1)  # Shape: [B, N, hidden_dim]

        else:
            # Flatten voxels into tokens: [B, C, H, W, D] -> [B, N, C]
            N = H * W * D
            x = x.view(B, C, N).permute(0, 2, 1)  # Shape: [B, N, C]

            # Project channels to hidden dimension
            x = self.input_proj(x)  # Shape: [B, N, hidden_dim]

        # Add [CLS] token to the beginning of the sequence
        cls_tokens = self.cls_token.expand(B, -1, -1)  # Shape: [B, 1, hidden_dim]
        x = torch.cat([cls_tokens, x], dim=1)  # Shape: [B, N+1, hidden_dim]

        # Adjust the positional embedding size if necessary
        if self.pos_embedding.size(1) != x.size(1):
            # Re-initialize positional embedding with correct size
            self.pos_embedding = nn.Parameter(
                torch.randn(1, x.size(1), self.hidden_dim, device=x.device)
            )

        # Add positional embeddings to input tokens
        x = x + self.pos_embedding[:, :x.size(1), :]

        # Pass through the transformer encoder
        x = self.transformer(x)  # Shape: [B, N+1, hidden_dim]

        # Extract the [CLS] token's representation (first token in sequence)
        cls_out = x[:, 0]  # Shape: [B, hidden_dim]

        # Final classification head
        logits = self.head(cls_out)  # Shape: [B, out_dim]

        # Return log-probabilities
        return F.log_softmax(logits, dim=1)

    
    
class regressionModel(LightningModule):
    """
    Pytorch Lightning module to train a brain age prediction model.

    Args:
        model (nn.Module): The neural network model to be trained.
        loss (str): The loss function to be used for training. (options are: 'KLDiv', 'CrossEntropy')
        lr (float): Learning rate for the optimizer.
        optim (str): Type of optimizer to use ('SGD' or 'Adam').
        image_type (str): Type of input images (e.g., 'features_SFCN').
        weight_decay (float): Weight decay for the optimizer. Defaults to 0.
        data_module: Data module containing training and validation data loaders.
        lr_sch (bool): Whether to use learning rate scheduling. Defaults to True.
        lr_sch_type (str): Type of learning rate scheduler to use. Options are 'ReduceLROnPlateau', 'StepLR', or 'OneCycleLR'. Defaults to 'StepLR'.
        max_epochs (int, optional): Maximum number of epochs for training. Defaults to 500.
        bin_range (list, optional): Range for binning ages. Defaults to [35, 100].
        bin_step (int, optional): Step size for binning ages. Defaults to 1.
        sigma (float, optional): Standard deviation for Gaussian smoothing in age binning. Defaults to 1.
    """
    def __init__(self, 
                 model, 
                 loss, 
                 lr, 
                 optim, 
                 image_type = 'features_SFCN', 
                 weight_decay=0, 
                 data_module = None, 
                 lr_sch = True, 
                 lr_sch_type='StepLR', 
                 max_epochs=500, 
                 bin_range = [35,100], 
                 bin_step=1, 
                 sigma = 1):
        
        super().__init__()
        self.model = model
        self.lr = lr
        self.lr_sch = lr_sch
        self.mae = torchmetrics.MeanAbsoluteError()
        self.optim = optim
        self.weight_decay = weight_decay
        self.lr_sch_type = lr_sch_type
        self.max_epochs = max_epochs
        self.data_module = data_module
        self.bin_range = bin_range
        self.bin_step = bin_step
        self.sigma = sigma
        self.image_type = image_type

        # Select loss function
        if loss == 'KLDiv':
            self.loss = my_KLDivLoss
        elif loss == 'CrossEntropy':
            self.loss = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported loss function: {loss}")
        
    def forward(self, x):
        """Forward pass through the model."""
        return self.model(x)
    
    def configure_optimizers(self):
        """Configures the optimizer and learning rate scheduler."""
        # Choose optimizer
        if self.optim == 'SGD':
            self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9, weight_decay=self.weight_decay)
        elif self.optim == 'Adam':
            self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer: {self.optim}")

        # Optionally add learning rate scheduler
        if self.lr_sch:
            if self.lr_sch_type == 'ReduceLROnPlateau':
                self.lr_scheduler = {
                    'scheduler': ReduceLROnPlateau(self.optimizer, mode='min', patience = 10, factor = 0.1, verbose=True),
                    'monitor': 'val_mae',
                    'interval': 'epoch',
                    'frequency': 1
                }
            elif self.lr_sch_type == 'StepLR':
                self.lr_scheduler = {
                    'scheduler': StepLR(self.optimizer, step_size=30, gamma=0.3, verbose=False),
                    'monitor': 'val_mae',
                    'interval': 'epoch',
                    'frequency': 1
                }
            elif self.lr_sch_type == 'OneCycleLR':
                max_lr = self.lr
                # total_steps = len(self.train_dataloader()) * self.max_epochs
                self.lr_scheduler = {
                    'scheduler': OneCycleLR(self.optimizer, max_lr=max_lr, steps_per_epoch=len(self.data_module.train_dataloader()), epochs=self.max_epochs),
                    'interval': 'step',
                    'frequency': 1
                }
            else:
                raise ValueError(f"Unsupported learning rate scheduler type: {self.lr_sch_type}. Must be either 'ReduceLROnPlateau', 'StepLR' or 'OneCycleLR'.")
            return{
                'optimizer': self.optimizer,
                'lr_scheduler': self.lr_scheduler
            }
        else:
            return self.optimizer
        
    def shared_step(self, batch, batch_idx, prefix):
        """
        Shared logic for training and validation steps.

        Args:
            batch: Input batch containing (x, y, participant_id).
            batch_idx: Batch index.
            prefix: 'train' or 'val' for logging.
        Returns:
            loss: Computed loss for the batch.
        """
        x, y, participant_id = batch
        batch_size = x.shape[0]
        y = y.float().squeeze(2).squeeze(2)
        label = y

        # Convert ages to soft labels (probability distributions)
        y_np, bc = num2vect(y.cpu().numpy(), self.bin_range, self.bin_step, self.sigma)
        y = torch.tensor(y_np, dtype=torch.float32).to(x.device)

        # Forward pass
        out = self.forward(x)
        y_hat = out

        # Convert logits to probabilities and predict age
        prob = torch.exp(y_hat)
        pred = torch.matmul(prob, torch.tensor(bc, dtype=torch.float32, device=prob.device))
        label_squeezed = label.squeeze().to(pred.device)
        mae = torch.mean(torch.abs(pred - label_squeezed))
        
        # Compute loss
        loss = self.loss(y_hat, y)

        # Log metrics
        self.log(f'{prefix}_loss', loss)
        self.log(f"{prefix}_mae", mae, on_step=(prefix=='train'), on_epoch=True, prog_bar=True, logger=True)
        return loss

    def training_step(self, batch, batch_idx):
        """Training step: calls shared_step with 'train' prefix."""
        return self.shared_step(batch, batch_idx, prefix='train')

    def validation_step(self, batch, batch_idx):
        """Validation step: calls shared_step with 'val' prefix."""
        return self.shared_step(batch, batch_idx, prefix='val')



class longitudinalRegressionModel(LightningModule):
    """
    Pytorch Lightning module for training a brain age prediction model with longitudinal-consistency constraint.
    
    Args:
        model (nn.Module): The neural network model to be trained.
        loss (str): The loss function to be used for training. (options are: 'KLDiv', 'CrossEntropy')
        lr (float): Learning rate for the optimizer.
        optim (str): Type of optimizer to use ('SGD' or 'Adam').
        image_type (str): Type of input images (e.g., 'features_SFCN').
        weight_decay (float): Weight decay for the optimizer. Defaults to 0.
        data_module: Data module containing training and validation data loaders.
        lr_sch (bool): Whether to use learning rate scheduling. Defaults to True.
        lr_sch_type (str): Type of learning rate scheduler to use. Options are 'ReduceLROnPlateau', 'StepLR', or 'OneCycleLR'. Defaults to 'StepLR'.
        max_epochs (int, optional): Maximum number of epochs for training. Defaults to 500.
        bin_range (list, optional): Range for binning ages. Defaults to [35, 100].
        bin_step (int, optional): Step size for binning ages. Defaults to 1.
        sigma (float, optional): Standard deviation for Gaussian smoothing in age binning. Defaults to 1.
        lambda_consistency_max (float, optional): Maximum value for the consistency loss weight. Defaults to 1.
    """
    def __init__(self, 
                 model, 
                 loss, 
                 lr, 
                 optim, 
                 image_type='features_SFCN', 
                 weight_decay=0, 
                 data_module = None, 
                 lr_sch = True, 
                 lr_sch_type='StepLR', 
                 max_epochs=500, 
                 bin_range = [35,100], 
                 bin_step=1, 
                 sigma = 1, 
                 lambda_consistency_max=1):
        
        super().__init__()
        self.model = model
        self.lr = lr
        self.lr_sch = lr_sch
        self.lr_sch_type = lr_sch_type
        self.optim = optim
        self.image_type = image_type
        self.weight_decay = weight_decay
        self.data_module = data_module
        self.max_epochs = max_epochs
        self.bin_range = bin_range
        self.bin_step = bin_step
        self.sigma = sigma
        self.lambda_consistency = 0.0  # Initial value for consistency loss weight
        self.lambda_consistency_max = lambda_consistency_max
        self.lambda_consistency_warmup_epochs = 10 # Number of epochs in which the weight of the consistency loss is 0
        self.lambda_ramup_epochs = 10 # Number of epochs in which the weight of the consistency loss is linearly ramped up to its maximum value
        self.mae = torchmetrics.MeanAbsoluteError()

        # Select loss function
        if loss == 'KLDiv':
            self.loss = my_KLDivLoss
        elif loss == 'CrossEntropy':
            self.loss = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported loss function: {loss}")
        
    def forward(self, x):
        """Forward pass through the model."""
        return self.model(x)
    
    def configure_optimizers(self):
        """Configures the optimizer and learning rate scheduler."""
        if self.optim == 'SGD':
            self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9, weight_decay=self.weight_decay)
        elif self.optim == 'Adam':
            self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer: {self.optim}")

        if self.lr_sch:
            if self.lr_sch_type == 'ReduceLROnPlateau':
                self.lr_scheduler = {
                    'scheduler': ReduceLROnPlateau(self.optimizer, mode='min', patience = 10, factor = 0.1, verbose=True),
                    'monitor': 'val_mae',
                    'interval': 'epoch',
                    'frequency': 1
                }
            elif self.lr_sch_type == 'StepLR':
                self.lr_scheduler = {
                    'scheduler': StepLR(self.optimizer, step_size=30, gamma=0.3, verbose=False),
                    'monitor': 'val_mae',
                    'interval': 'epoch',
                    'frequency': 1
                }
            elif self.lr_sch_type == 'OneCycleLR':
                max_lr = self.lr
                # total_steps = len(self.train_dataloader()) * self.max_epochs
                self.lr_scheduler = {
                    'scheduler': OneCycleLR(self.optimizer, max_lr=max_lr, steps_per_epoch=len(self.data_module.train_dataloader()), epochs=self.max_epochs),
                    'interval': 'step',
                    'frequency': 1
                }
            else:
                raise ValueError(f"Unsupported learning rate scheduler type: {self.lr_sch_type}. Must be either 'ReduceLROnPlateau', 'StepLR' or 'OneCycleLR'.")
            return{
                'optimizer': self.optimizer,
                'lr_scheduler': self.lr_scheduler
            }
        else:
            return self.optimizer
        
    def shared_step(self, batch, batch_idx, prefix):
        """
        Shared logic for training and validation steps.

        Args:
            batch: Input batch containing (images1, images2, ages1, ages2, flags, participant_ids).
            batch_idx: Batch index.
            prefix: 'train' or 'val' for logging.
        Returns:
            loss: Computed loss for the batch.
        """
        # Unpack the batch
        images1, images2, ages1, ages2, flags, participant_ids = batch
        batch_size = images1.shape[0]

        # Transform ages to soft labels (probability distributions)
        ages1_np, bc = num2vect(ages1.cpu().numpy(), self.bin_range, self.bin_step, self.sigma)
        ages2_np, _ = num2vect(ages2.cpu().numpy(), self.bin_range, self.bin_step, self.sigma)
        ages1_soft = torch.tensor(ages1_np, dtype=torch.float32).to(images1.device)
        ages2_soft = torch.tensor(ages2_np, dtype=torch.float32).to(images2.device)

        # Compute predictions for both sets of images
        out1 = self.forward(images1)
        out2 = self.forward(images2)

        # Extract logits depending on architecture
        y_hat1 = out1
        y_hat2 = out2

        # Calculate probabilities
        prob1 = torch.exp(y_hat1)
        prob2 = torch.exp(y_hat2)

        # Calculate predicted ages from probabilities
        pred1 = torch.matmul(prob1, torch.tensor(bc, dtype=torch.float32, device=prob1.device))
        pred2 = torch.matmul(prob2, torch.tensor(bc, dtype=torch.float32, device=prob2.device))

        # Calculate Mean Absolute Error for each prediction
        mae1 = torch.mean(torch.abs(pred1 - ages1.to(pred1.device)))
        mae2 = torch.mean(torch.abs(pred2 - ages2.to(pred2.device)))
        mae = (mae1 + mae2) / 2

        # Calculate the primary loss
        primary_loss1 = self.loss(y_hat1, ages1_soft)
        primary_loss2 = self.loss(y_hat2, ages2_soft)
        primary_loss = (primary_loss1 + primary_loss2) / 2

        # Compute the longitudinal-consistency loss based on flags
        count = 0
        consistency_loss = 0
        eps = 1e-6  # To avoid division by zero
        for i in range(batch_size):
            if flags[i]:  # Same subject
                pred_difference = pred2[i] - pred1[i]
                gt_difference = ages2[i] - ages1[i]
                consistency_loss += torch.abs((pred_difference / (gt_difference + eps)) - 1)
                count += 1

        if count != 0:
            consistency_loss /= count
        else:
            consistency_loss = 0

        # Total loss: primary + weighted consistency
        loss = primary_loss + self.lambda_consistency * consistency_loss

        # Log metrics
        self.log(f"{prefix}_loss", loss)
        self.log(f"{prefix}_primary_loss", primary_loss)
        self.log(f"{prefix}_consistency_loss", consistency_loss)
        self.log(f"{prefix}_mae", mae, prog_bar=True, logger=True)
        if prefix == "train":
            self.log("lambda_consistency", self.lambda_consistency)

        return loss
    
    def training_step(self, batch, batch_idx):
        """Training step: calls shared_step with 'train' prefix."""
        return self.shared_step(batch, batch_idx, prefix='train')

    def validation_step(self, batch, batch_idx):
        """Validation step: calls shared_step with 'val' prefix."""
        return self.shared_step(batch, batch_idx, prefix='val')

    def on_train_epoch_start(self):
        """
        Adjusts lambda_consistency at the start of each epoch for warmup and ramp-up.
        """
        if self.current_epoch < self.lambda_consistency_warmup_epochs:
            self.lambda_consistency = 0.0
        elif self.current_epoch < self.lambda_consistency_warmup_epochs + self.lambda_ramup_epochs:
            # Linearly increase lambda_consistency from 0 to lambda_consistency_max
            progress = (self.current_epoch - self.lambda_consistency_warmup_epochs) / self.lambda_ramup_epochs
            self.lambda_consistency = self.lambda_consistency_max * progress
        else:
            self.lambda_consistency = self.lambda_consistency_max

    def on_validation_epoch_end(self):
        """
        Logs the mean validation MAE at the end of each validation epoch.
        """
        val_mae_values = self.trainer.callback_metrics.get('val_mae', [])
        mean_val_mae = torch.tensor(val_mae_values).mean().item()
        self.log('mean_val_mae', mean_val_mae, prog_bar=True, logger=True)