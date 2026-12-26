# Source attribution

- GNOT attention and expert blocks: Hao et al., `baselines/GNOT/models/mmgpt.py`. No license file was present in this checkout; no replacement license is asserted.
- LNO: Wang & Wang, `LatentNeuralOperator/LNO-PyTorch/ForwardProblem/module/model.py`, retained vanilla attention and PhCA; MIT text included.
- Transolver: Wu et al., `transolver/Physics_Attention.py` and irregular-mesh residual blocks; MIT text included.
- LaMO: Tiwari et al., `LaMO/model/mamba_2D_v2.py`; Hydra implementation credits Hwang, Lahoti, Puduppully, Dao and Gu (2024). MIT text included. The unfused path uses reference tensor SSD and gated normalization, without compiled Mamba dependencies.
- MWT filter construction: `Tau_BNO-main/models/MWNO/utils.py`, original method Gupta, Xiao & Bogdan; Tau_BNO MIT text included.
- FNO structure: Li et al. / RealPDEBench `model/fno.py`, reduced to one temporal axis. RealPDEBench is CC BY-NC 4.0; task adaptations are documented.
- WNO structure: Tripura & Chakraborty via Tau_BNO `models/WNO`; ptwt backend and joint-state I/O are documented adaptations.
- KoNODE equations: Bai & Ding, `KoNODE/main.py`, rewritten as a batched augmented vector field with condition-dependent initialization. No upstream license file was present; no replacement license is asserted.
- SC-FNO training method: Behroozi, Shen & Kifer, official ODE sensitivity notebooks. Requires reference sensitivity targets, not parameter modulation.

- KAN: Blealtan efficient-kan, MIT, commit `7b6ce1c87f18c8bc90c208f6b494042344216b11`. Core copied unchanged to `_upstream/kan.py`; task input/output wrapper is separate. EfficientKAN_MIT.txt included.
- Transformer and Mamba regressor backbones: Tau_BNO-main/models/OperatorFree/{TransformerBackbone,MambaBackbone,NN,layers}.py; retain RMSNorm/MLP and backbone calculations, remove project imports/BaseModel facade, set declared width/depth/dropout. Tau_BNO MIT text included.
- Mamba-1: Tri Dao and Albert Gu, state-spaces/mamba commit `e9594ce1c732d97440f0332fdc43170a2294dbfa`, Apache-2.0. Retain official initialization and selective_scan_ref with equivalent Torch layout operations; implement the official unfused full-sequence forward without streaming cache or fused inner kernel. Dispatch to official selective_scan_fn on CUDA if installed, otherwise use the retained PyTorch reference. Mamba_APACHE.txt included. Remote source URLs and original SHA256 are in `_upstream/operatorfree_sources.json`.
- Laplace-NO (`laplace_no`): Cao et al., `baselines/neural_model/Laplace-Neural-Operator/1D_Duffing_c0/main.py`, retained `PR` pole-residue layer and `LNO1d` structure with query-time input grid and float32/exp overflow safety.
- hpFNOx family (`fnox`, `hp_fnox`, `hp_fnoc`): Jing et al. (ICLR 2026), `baselines/neural_model/hpFNOx/models.py`, retained `CoupledMLPSpectralConv1d`, P1+L2+G_coupled+Q2c+LayerNorm configuration, and lightweight hypernetwork additive shift modulation.
- SAOT (`saot`): Zhou et al. (AAAI 2026), `baselines/neural_model/SAOT/model/{SAOT_Irregular_Mesh,Spectral_Attention,torch_wavelets_1D}.py` and `linear_transformers/attention/linear_attention.py`; omitted `timm` dependency.
- CoEvol-NO (`coevol_no`): Zeng et al. (ICML 2026), `baselines/neural_model/CoEvol-NO/coevol_no/{layers,analytical,attention,blocks}.py`; omitted `timm` dependency.
- KANO (`kano`): Lee et al. (ICLR 2026), `baselines/neural_model/KANO/G_1/KANO_G_1.ipynb` & `DW/full/KANO_DW_full.ipynb`; factored O(N^2) Kohn-Nirenberg PDO reusing pinned `_upstream/kan.py`.

## paper_v1 references

- FEDONet (Sojitra et al.), [Burgers notebook, cell 0](https://github.com/as26101999/Fourier-Embedded-DeepONets/blob/3edddef818d5f6a295a3d8a783be676819b0b843/Burgers/Burgers_number_of_training_samples.ipynb). Independent 1D time adaptation with fixed Gaussian Fourier features and per-variable coefficients.
- DeepONet uses the activated trunk in deeponet/seq2seq/learner/nn/deeponet.py. hpFNOx follows the full-spectrum affine decoder and shared local-input shift in hpFNOx/models.py, with a compressed latent space and tied normalization affine. CoEvol-NO follows the NS branch initialization and stochastic depth with a multivariate adaptation of coevol_no/wrapper.py.
- [Source hashes](../_upstream/paper_v1_sources.json) and [configuration and validation scope](../../../docs/operators/notes/PAPER_V1.md). External repositories are needed only for author comparisons.
