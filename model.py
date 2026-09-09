import torch 
from torch import nn
import torchvision
import torchvision.models as models
import pennylane as qml


n_qubits = 4 #number of quntum bits 
dev = qml.device('default.qubit',wires=n_qubits)

#make the circuit [DANGER]
@qml.qnode(dev,interface='torch')
def qunatum_circuit(inputs,weights):
  qml.AngleEmbedding(inputs,wires=range(n_qubits))
  qml.BasicEntanglerLayers(weights,wires=range(n_qubits))
  return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

class QuantumLayer(nn.Module):
  def __init__(self,
               n_qubits:int=n_qubits,
               n_layers:int=2):
    
    super().__init__()
    weight_shape = {'weights':(n_layers,n_qubits)}
    self.q_layer = qml.qnn.TorchLayer(qunatum_circuit,weight_shape)

  def forward(self,x):
    return self.q_layer(x)



class effnet_b0_qml_v0(nn.Module):

  def __init__(self,
               num_meta_features:int=19,
               n_qubits:int=4):
    super().__init__()
    
    #1.Image Brach:
    weights = models.EfficientNet_B0_Weights.DEFAULT
    self.backbone = models.efficientnet_b0(weights=weights)

    in_features = self.backbone.classifier[1].in_features #Grab in_features
    
    for param in self.backbone.parameters():
      param.requires_grad = False

    self.backbone.classifier = nn.Identity()
    self.backbone.eval()

    #2. Meta-data
    self.meta_branch = nn.Sequential(
        nn.Linear(num_meta_features,32),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(32,16),
        nn.ReLU()
    )

    #3. Fusion: backbone + classifier head and pre-qml
    self.pre_quantum = nn.Sequential(
        nn.Linear(in_features+16,32),
        nn.ReLU(),
        nn.Linear(32,n_qubits),
        nn.Tanh() #squash to [-1,1], suits angleembedding roation inputs
    )

    #4. Quantum Layer 
    self.quantum = QuantumLayer(n_qubits=n_qubits)

    #5.CLassifier
    self.classifier = nn.Sequential(
        nn.Linear(n_qubits,8),
        nn.ReLU(),
        nn.Linear(8,1)
    )
  
  # def train(self,mode:bool=True):
  #   super().train(mode)
  #   self.backbone.eval()
  #   return self

  def forward(self, x, m):
    img_f = self.backbone(x)
    

    meta_f = self.meta_branch(m)
    
    fuse = torch.cat([img_f, meta_f], dim=1)
    q_in = self.pre_quantum(fuse)

    q_out = self.quantum(q_in.cpu()).to(q_in.device)

    logit = self.classifier(q_out)

    return logit

def load_quantum_model(model_path:str,
                       num_meta_features:int=19,
                       n_qubits:int=4):

  model = effnet_b0_qml_v0(num_meta_features=num_meta_features,
                           n_qubits=n_qubits)

  model.load_state_dict(torch.load(model_path,map_location=torch.device('cpu')))
  model.eval()

  wts = models.EfficientNet_B0_Weights.DEFAULT
  transform = wts.transforms()

  return model,transform