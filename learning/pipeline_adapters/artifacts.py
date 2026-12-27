
class DataFactoryArtifacts:
    def __init__(self) -> None:
        # DAIML specific
        self.loaderset_phi = None 
        self.loaderset_a = None
        self.num_of_conditions = None 
        # simple specific
        self.datasets = None
        self.loaderset = None
        # sequence specific
        self.train_loader = None  # pooled DataLoader over all windows for full-minibatch training
        self.window = None        # number of stacked time frames per sample
        # common
        self.dim_of_input = None 
        self.dim_of_label = None 
        self.input_mean_vector = None
        self.input_scale_vector = None
        self.label_mean_vector = None
        self.label_scale_vector = None
        self.input_label_map = None  # a dict mapping input and label names to column indices in data files

class ModelFactoryArtifacts:
    def __init__(self) -> None:
        # DAIML specific
        self.phi_net = None
        self.h_net = None
        # simple specific
        self.simple_net = None
        # sequence specific
        self.sequence_net = None
        # rotor net specific
        self.rotor_net = None
        # WIBA specific (learning/wiba_trainer.py)
        self.wiba_net_factory = None
        self.wiba_data = None        # training data with its in-run hold-out
        self.wiba_trainer = None
        self.wiba_checkpoint = None  # loaded checkpoint (test pipeline)
        # common
        self.config = None


class ValidatorArtifacts:
    def __init__(self) -> None:
        self.in_run_validate = None  # callable function for validation during training

