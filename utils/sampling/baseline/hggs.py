"""HGGS GF Eq4 + Gaussian-mixture stratified MGS Eq5, trajectory adaptation.

Interpolation returns *desired coordinates* only. The workflow projects onto
fresh canonical proposals; the original biological model is never interpolated.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class HGGSConfig:
    gf_fraction: float = .5  # Official HGGS: GF retains 50% of final budget (5k of 10k), MGS generates 50%.
    coarse_multiplier: int = 2  # Coarse pool size = coarse_multiplier * gf_count (= 10k for 10k target).
    boundary_fraction: float = .4  # 40% of GF = 20% of coarse bank (2k); GF-2 global residual = 30% of coarse (3k).
    neighbors: int = 5
    output_sketch: int = 64
    crossover_fraction: float = .6
    mixture: bool = True
    global_steps: int = 5
    mgs_cycles: int = 10  # Aligned with TaskConfig default iter_count=10 & OGAS SBAL 10 rounds (10 x 500 = 5,000 MGS).
    gradient_metric: str = 'l2_ratio'  # Official dataloader.py: ||dy||_2 / ||dx||_2 ('squared_ratio' for paper Eq.4).
    gf_stage_epochs: int | None = None
    gf_total_epochs: int | None = None  # Default None -> 0.6 * cfg.epochs[-1] (= 120 for 200-epoch protocol).
    mgs_total_epochs: int | None = None  # Default None -> cfg.epochs[-1] (= 200, aligned with OGAS/PEAKS/ERACS).
    mgs_acquisition_fraction: float = .6  # 120 acquisition (10 x 12) + 80 final-cohort finish = 200 epochs.
    lr_schedule: str = 'wsd'  # Unified continual protocol: Warmup -> Stable (120 ep) -> Cosine Decay (80 ep).
    fixed_steps_per_epoch: bool = True  # Fixed steps/epoch = ceil(final_budget / batch_size) (15,800 total steps).
    retrain_final: bool = False  # Optional clean cold-start cfg.epochs[-1] retrain on the final collected cohort.

    def validate(self):
        if min(self.coarse_multiplier,self.neighbors,self.output_sketch,self.global_steps,self.mgs_cycles)<1:
            raise ValueError('Invalid HGGS dimensions')
        if (not 0<self.gf_fraction<1 or not 0<self.boundary_fraction<1
                or not 0<self.crossover_fraction<1 or not 0<self.mgs_acquisition_fraction<1):
            raise ValueError('Invalid HGGS proportions')
        if self.gradient_metric not in ('l2_ratio','squared_ratio'):
            raise ValueError('Invalid HGGS gradient metric')
        if self.lr_schedule not in ('wsd','cosine'):
            raise ValueError('Invalid HGGS lr_schedule')
        if self.gf_stage_epochs is not None and self.gf_stage_epochs<1:
            raise ValueError('Invalid HGGS GF stage epochs')
        if self.gf_total_epochs is not None and self.gf_total_epochs<1:
            raise ValueError('Invalid HGGS GF total epochs')
        if self.mgs_total_epochs is not None and self.mgs_total_epochs<2:
            raise ValueError('Invalid HGGS MGS total epochs')
        return self


def gradient_degree(inputs,outputs,neighbors=5,*,metric='l2_ratio'):
    x=np.asarray(inputs,dtype=np.float64);y=np.asarray(outputs,dtype=np.float64)
    if metric not in ('l2_ratio','squared_ratio'):raise ValueError('Invalid HGGS gradient metric')
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid HGGS GF domain')
    nearest=NearestNeighbors(n_neighbors=min(neighbors+1,len(x))).fit(x)
    scores=np.empty(len(x))
    # Bounded neighbor queries: never construct/store an N by N distance matrix.
    for start in range(0,len(x),128):
        _,ids=nearest.kneighbors(x[start:start+128])
        for local,row in enumerate(ids):
            i=start+local;row=row[row!=i][:neighbors]
            distance=np.sum((x[row]-x[i])**2,axis=1)
            if (distance<=1e-24).any():raise ValueError('Duplicate HGGS input embeddings')
            y_dist_sq=np.sum((y[row]-y[i])**2,axis=1)
            if metric=='l2_ratio':
                scores[i]=np.mean(np.sqrt(y_dist_sq)/np.sqrt(distance))
            else:
                scores[i]=np.mean(y_dist_sq/distance)
    if not np.isfinite(scores).all():raise FloatingPointError('Nonfinite HGGS gradient degree')
    return scores


class MultigridGenetic:
    def __init__(self,seed=42,config=HGGSConfig()):
        self.config=config.validate();self.rng=np.random.default_rng(seed);self.seed=seed;self.cycles=0
        self.inputs=None;self.high=None;self.middle=None;self.degeneracy=None;self.proposed=0

    def refresh(self,inputs,residuals):
        self.inputs=np.asarray(inputs,dtype=np.float64)
        residuals=np.asarray(residuals,dtype=np.float64)
        if len(residuals)<3 or residuals.shape!=(len(self.inputs),) or not np.isfinite(residuals).all():
            raise ValueError('HGGS MGS needs at least three finite revealed residuals')
        self.degeneracy=None
        if self.config.mixture and len(np.unique(residuals))>=3:
            gmm=GaussianMixture(n_components=3,random_state=self.seed+self.cycles,reg_covar=1e-8).fit(residuals[:,None])
            labels=gmm.predict(residuals[:,None]);order=np.argsort(gmm.means_[:,0])
            self.high=np.flatnonzero(labels==order[2]);self.middle=np.flatnonzero(labels==order[1])
        else:self.high=self.middle=np.array([],dtype=int)
        if len(self.high)<2 or not len(self.middle):
            # Author code also falls back from GMM to residual quantiles.
            order=np.argsort(residuals,kind='stable');cut=max(1,len(order)//3)
            self.high=order[-max(2,cut):];self.middle=order[cut:-max(2,cut)]
            if not len(self.middle):self.middle=order[:1]
            self.degeneracy='author-supported residual-quantile fallback'
        self.cycles+=1

    def propose(self,count):
        if self.inputs is None:raise RuntimeError('Refresh HGGS revealed residual strata first')
        targets=[];parents=[];crossovers=0
        fraction=self.config.crossover_fraction
        crossover_quota=int(np.floor((self.proposed+count)*fraction))-int(np.floor(self.proposed*fraction))
        for position in range(count):
            crossover=position<crossover_quota
            if crossover:a,b=self.rng.choice(self.high,2,replace=False);crossovers+=1
            else:a=self.rng.choice(self.high);b=self.rng.choice(self.middle)
            alpha=self.rng.random(self.inputs.shape[1])
            targets.append(alpha*(self.inputs[a]-self.inputs[b])+self.inputs[b]);parents.append([int(a),int(b)])
        self.proposed+=count
        return np.asarray(targets),dict(cycle=self.cycles,crossover_count=crossovers,mutation_count=count-crossovers,
            parent_indices=parents,strata_fallback=self.degeneracy,rule='HGGS MGS Eq5 high-high/high-middle boxes')

    def state_dict(self):return dict(config=self.config.__dict__,rng=self.rng.bit_generator.state,
        inputs=self.inputs,high=self.high,middle=self.middle,cycles=self.cycles,degeneracy=self.degeneracy,proposed=self.proposed)
    def load_state_dict(self,state):
        if state['config']!=self.config.__dict__:raise ValueError('HGGS settings changed')
        self.rng.bit_generator.state=state['rng']
        for key in ('inputs','high','middle','cycles','degeneracy','proposed'):setattr(self,key,state[key])
