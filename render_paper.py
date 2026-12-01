"""Build the updated standalone paper from frozen analysis artifacts only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MAT=Path(__file__).resolve().parent
OUT=MAT; RES=MAT/'results'
dev=pd.read_csv(RES/'development_bootstrap.csv').set_index('model')
test=pd.read_csv(RES/'test_bootstrap.csv').set_index('model')
sens=pd.read_csv(RES/'coarse_group_bootstrap.csv').set_index('model')
pen=pd.read_csv(RES/'degree3_penalty_curve.csv').groupby('alpha').agg(mean=('cv_rmse_mpa','mean'),sd=('cv_rmse_mpa','std'),train=('train_rmse_mpa','mean')).reset_index()
knn=pd.read_csv(MAT/'data/knn_flexibility.csv').groupby('k').agg(mean=('cv_rmse_mpa','mean'),sd=('cv_rmse_mpa','std'),train=('train_rmse_mpa','mean')).reset_index().sort_values('k',ascending=False)
protocol=json.loads((MAT/'protocol.json').read_text())
complete=json.loads((MAT/'test_evaluation_completed.json').read_text())
assert complete['model_settings_changed_after_test'] is False
meta_file=MAT/'paper_metadata.json'
if not meta_file.exists():meta_file.write_text(json.dumps({'code_url':'','video_url':''},indent=2))
metadata=json.loads(meta_file.read_text())

labels={'Mean':'Training mean','OLS':'OLS baseline','Polynomial':'Polynomial','kNN':'kNN'}
def row(name,df):
    s=df.loc[name]
    d='0 (reference)' if name=='OLS' else f"${s.delta_vs_ols_mpa:.3f}\\;[{s.delta_ci_low:.3f},\\,{s.delta_ci_high:.3f}]$"
    return f"{labels[name]} & ${s.rmse_mpa:.3f}\\;[{s.rmse_ci_low:.3f},\\,{s.rmse_ci_high:.3f}]$ & {d} \\\\\n"

main_rows=''
for label,df in [('Development: pooled outer-fold predictions (810 rows / 342 mixtures)',dev),('One-time test: frozen models (195 rows / 86 mixtures)',test)]:
    main_rows+='\\multicolumn{3}{l}{\\textit{'+label+'}}\\\\\n'
    main_rows+=''.join(row(n,df) for n in ['Mean','OLS','Polynomial','kNN'])+'\\addlinespace\n'
sens_rows=''.join(row(n,sens) for n in ['Mean','OLS','Polynomial','kNN'])

def coords(xs,ys):return ' '.join(f'({x:.8g},{y:.8g})' for x,y in zip(xs,ys))
def curve(xs,m,s,t,p):
    return r'''\addplot[name path=%sU,draw=none,forget plot] coordinates {%s};
\addplot[name path=%sL,draw=none,forget plot] coordinates {%s};
\addplot[blue!12,draw=none,forget plot] fill between[of=%sU and %sL];
\addplot[blue!60!black,thick,mark=*,mark size=1pt] coordinates {%s};\addlegendentry{CV}
\addplot[orange!85!black,dashed,thick] coordinates {%s};\addlegendentry{Training}
\addplot[black!55,densely dotted,forget plot] coordinates {%s};
'''%(p,coords(xs,m+s),p,coords(xs,m-s),p,p,coords(xs,m),coords(xs,t),coords([min(xs),max(xs)],[10.70570287]*2))
pen_plot=curve(pen.alpha.to_numpy(),pen['mean'].to_numpy(),pen.sd.to_numpy(),pen.train.to_numpy(),'p')
knn_plot=curve(1/knn.k.to_numpy(),knn['mean'].to_numpy(),knn.sd.to_numpy(),knn.train.to_numpy(),'k')
forest=''
for df,color,offset in [(dev,'blue!65!black',.10),(test,'orange!85!black',-.10)]:
    triples=[]
    for i,name in enumerate(['Polynomial','kNN'],start=1):
        s=df.loc[name]
        triples.append(f"({s.delta_vs_ols_mpa:.7f},{i+offset:.2f}) += ({s.delta_ci_high-s.delta_vs_ols_mpa:.7f},0) -= ({s.delta_vs_ols_mpa-s.delta_ci_low:.7f},0)")
    forest+=r'\addplot+[only marks,color='+color+r',mark=*,mark size=2pt,error bars/.cd,x dir=both,x explicit] coordinates {'+' '.join(triples)+r'};'+ '\n'
    forest+='\\addlegendentry{'+('Development OOF' if offset>0 else 'Locked test')+'}\n'

# Export conventional figures alongside the inline vector figures in the paper.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.4,2.9))
for df,color,offset,label in [(dev,'#126b85',.1,'Development OOF'),(test,'#bc6e32',-.1,'Locked test')]:
    for i,name in enumerate(['Polynomial','kNN'],start=1):
        s=df.loc[name]
        ax.errorbar(s.delta_vs_ols_mpa,i+offset,xerr=[[s.delta_vs_ols_mpa-s.delta_ci_low],[s.delta_ci_high-s.delta_vs_ols_mpa]],fmt='o',capsize=4,color=color,label=label if i==1 else None)
ax.axvline(0,color='#7b8790',linestyle='--');ax.set_yticks([1,2],['Polynomial','kNN']);ax.set_xlabel('RMSE(model) - RMSE(OLS), MPa; negative favors model');ax.legend(frameon=False);ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(RES/'paired_comparison.png',dpi=220);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9.3,3.5))
for a,x,m,s,t in [(axes[0],pen.alpha.to_numpy(),pen['mean'].to_numpy(),pen.sd.to_numpy(),pen.train.to_numpy()),(axes[1],1/knn.k.to_numpy(),knn['mean'].to_numpy(),knn.sd.to_numpy(),knn.train.to_numpy())]:
    a.fill_between(x,m-s,m+s,color='#dcecf2');a.plot(x,m,'o-',color='#126b85',markersize=3,label='CV');a.plot(x,t,'--',color='#b66a2e',label='Training');a.axhline(10.70570287,color='gray',linestyle=':',label='OLS CV');a.set_xscale('log');a.set_ylabel('RMSE (MPa)');a.grid(axis='y',alpha=.2)
axes[0].set_xlabel('Degree-3 ridge penalty alpha');axes[0].set_ylim(0,32);axes[0].legend(frameon=False,fontsize=8)
axes[1].set_xlabel('kNN flexibility 1/k');axes[1].set_xticks([.02,.1,.5,1],['1/50','1/10','1/2','1']);axes[1].set_ylim(0,16)
fig.tight_layout();fig.savefig(RES/'flexibility.png',dpi=220);plt.close(fig)

pred=pd.read_csv(RES/'test_predictions.csv')
concentration=[]
for name in ['OLS','Polynomial','kNN']:
    temp=pred.assign(squared_error=(pred.actual_mpa-pred[name])**2)
    grp=temp.groupby('mixture_id').squared_error.sum().sort_values(ascending=False)
    concentration.append({'model':name,'largest_error_mixture':int(grp.index[0]),'sse_fraction':float(grp.iloc[0]/grp.sum())})
concentration_frame = pd.DataFrame(concentration)
concentration_path = RES/'test_error_concentration.csv'
if concentration_path.exists():
    existing = pd.read_csv(concentration_path)
    assert existing['model'].tolist() == concentration_frame['model'].tolist()
    assert np.array_equal(existing['largest_error_mixture'], concentration_frame['largest_error_mixture'])
    assert np.allclose(existing['sse_fraction'], concentration_frame['sse_fraction'])
else:
    concentration_frame.to_csv(concentration_path, index=False)
fig,axes=plt.subplots(1,3,figsize=(10,3.2))
for a,name in zip(axes,['OLS','Polynomial','kNN']):
    a.scatter(pred.actual_mpa,pred[name],s=13,alpha=.6,color='#126b85');a.plot([0,100],[0,100],'--',color='gray');a.set_xlim(0,100);a.set_ylim(0,100);a.set_xlabel('Observed strength (MPa)');a.set_title(name)
axes[0].set_ylabel('Predicted strength (MPa)');fig.tight_layout();fig.savefig(RES/'test_predictions.png',dpi=220);plt.close(fig)

code_text=(r'Code and artifacts: \url{'+metadata['code_url']+'}.') if metadata.get('code_url') else r'Code and artifacts are packaged in \texttt{analysis\_complete\_materials.zip}. A shareable repository/notebook URL remains to be added before final submission.'

body=r'''
\documentclass{article}
\PassOptionsToPackage{numbers,sort&compress}{natbib}
\usepackage[final,main]{neurips_2026}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb,booktabs,url}
\usepackage{courier}
\usepackage{placeins}
\usepackage[hidelinks]{hyperref}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots,fillbetween}
\pgfplotsset{compat=1.18}
\makeatletter
\renewcommand{\@noticestring}{ESE 5420 course project. Analysis Complete checkpoint, November 30, 2026.}
\makeatother
\title{Concrete Strength for Unseen Mixtures:\\Linear, Polynomial, and kNN Regression}
\author{Yujun Liu \quad Kuanrong Li \quad Yuanrui Wu\\Group LLW \quad ESE 5420}
\begin{document}
\maketitle
\begin{abstract}
For an unseen concrete recipe, how much do polynomial regression and $k$-nearest neighbors (kNN) improve strength prediction over linear regression, and when does flexibility stop helping? We evaluate 1,005 cleaned observations from 428 recorded mixtures, keeping all ages of each recipe together. Grouped nested validation selects polynomial and kNN settings; an unchanged 86-mixture test is evaluated once after protocol freeze. Test RMSE is 9.585 MPa for linear regression, 8.464 for polynomial regression, and 7.206 for kNN. Paired mixture bootstrapping gives RMSE differences from linear regression of $-1.121$ MPa (95\% interval $[-4.109,1.887]$) and $-2.379$ MPa ($[-3.739,-0.990]$), respectively. Only the kNN interval excludes zero. A degree-three penalty curve shows a validation turn-up under weak regularization. Near-zero ingredient neighbors are rare, but broader recipe proximity remains a limitation on extrapolation claims.
\end{abstract}

\section{Introduction}
Concrete strength prediction provides a practical comparison of global additive, nonlinear parametric, and local regression. Predictors describe ingredient quantities and curing age, and the response is measured compressive strength. Our question is quantitative: how much do polynomial regression and kNN lower RMSE relative to ordinary least squares (OLS) on \emph{unseen recorded mixtures}, and where does extra flexibility cease to help?

A recipe often appears at several curing ages. Random row splitting can place one age of a mixture in training and another in validation, evaluating a familiar recipe rather than a new one. We therefore preserve the mixture-grouped partition introduced at the baseline checkpoint. This analysis extends the early draft with paired uncertainty on both development and test predictions, a recipe-distance audit, a stricter-group sensitivity analysis, and a ridge-penalty curve. It also replaces planned tests with the completed single test evaluation. The main result is deliberately qualified: the polynomial advantage is uncertain on the test set, whereas the kNN difference is negative throughout its paired interval.

\section{Related work}
Yeh's public concrete benchmark~\cite{uci} motivates the application; the dataset identifies neural-network modeling as its introductory study. Our contribution is a comparison of the course regression methods under a specified new-recipe evaluation target, rather than a new learning architecture or a claim to match results obtained under other splits. Roberts et al.~\cite{roberts} explain how dependence and blocking affect validation and the distinction between interpolation and extrapolation. Their analysis motivates grouping recorded recipes, and our distance audit asks how much proximity remains after exact grouping. Bengio and Grandvalet~\cite{bengio} show why naive fold-based variance estimates can be misleading; we retain fold spread descriptively and add paired group-resampling comparisons. Estimation uses scikit-learn~\cite{sklearn}.

\section{Data, grouping, and frozen design}
\paragraph{Source and cleaning.}
The UCI Concrete Compressive Strength dataset~\cite{uci} has 1,030 rows, eight numerical inputs, and strength in MPa: \url{https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength}. The seven ingredient inputs are cement, slag, fly ash, water, superplasticizer, coarse aggregate, and fine aggregate (kg/m$^3$); the eighth input is age (days). No missing or nonfinite values were found. We removed 25 fully duplicate rows, retaining first occurrences, leaving 1,005 rows. Nine further rows share all inputs but have different strengths; these distinct responses remain in their recipe group. The data license is CC BY 4.0.

\paragraph{Recipe IDs and validation.}
An exact recipe ID is its seven ingredient quantities, excluding age and target. The 428 groups include 182 observed at multiple ages. The original \texttt{GroupShuffleSplit} assignment (20\% of groups, seed 42) is unchanged: 342 recipes / 810 rows for development, 86 / 195 for test. Deterministic grouped five-fold CV yields five outer validation folds of 162 rows. Every inner and outer split keeps whole recipes together; all learned model transformations are fitted on the relevant training portion.

\paragraph{Protocol freeze and one test pass.}
Full-development tuning had already selected degree three with ridge $\alpha=1$ and kNN $k=2$ in the November 16 draft. We retained those specifications after development diagnostics, wrote a protocol with hashes of code, data, splits, and development predictions, and then fitted each model on all 810 development rows. Only afterward did one test prediction pass access the 195 held-out responses. Saved predictions are reused for uncertainty and figures; no settings, seed, or split were changed after seeing test outcomes. The original test was not replaced by the stricter-group sensitivity split.

\section{Models and comparison procedure}
\paragraph{Course baselines.}
The training-mean predictor uses the training portion's mean strength. OLS minimizes squared error with an intercept and eight coefficients, and has no tuning parameter. Its fold-fitted standardizer does not change the unpenalized linear function class. Both baselines share the same evaluation rows as the other methods.

\paragraph{Polynomial ridge and kNN.}
The polynomial pipeline generates all nonconstant monomials and interactions through degree $d$, standardizes each expanded feature within training data, and solves
\begin{equation}
\min_{b,\beta}\ \sum_{i\in\mathcal T}
 (y_i-b-\widetilde\phi_d(x_i)^\top\beta)^2+\alpha\|\beta\|_2^2.
\end{equation}
The intercept is unpenalized. Degrees $1,2,3$ give 8, 44, and 164 expanded predictors, respectively (165 coefficients including the degree-three intercept). The original search grid is $\alpha=10^j$, $j=-4,\ldots,4$. kNN uses uniform weights, Euclidean distance after training-fitted standardization of the eight raw inputs, and $k=1,\ldots,50$. Smaller $k$ means more flexibility.

For each outer fold, five inner recipe folds select degree/penalty jointly for the polynomial family and select $k$ for kNN by minimum mean validation MSE. A fresh fit on the entire outer training portion predicts the excluded outer recipes. The paired development analysis uses those stored nested out-of-fold (OOF) predictions, rather than the best full-development tuning score. A separate fixed-degree diagnostic sweeps $\alpha=10^{-8},\ldots,10^8$; this expanded visualization grid does not alter the frozen test specifications.

\paragraph{Paired mixture bootstrap.}
For any prediction set, RMSE is $\sqrt{n^{-1}\sum_i(y_i-\widehat y_i)^2}$ in MPa. Define $\Delta_m=\operatorname{RMSE}(m)-\operatorname{RMSE}(\mathrm{OLS})$; negative values favor method $m$. We draw 5,000 samples of mixture IDs with replacement, include every age of a sampled mixture with its multiplicity, and use \emph{the same draw for all models}. Each draw recomputes both RMSEs before subtraction. Percentiles 2.5 and 97.5 form the 95\% intervals. Seeds are fixed at 5,420,001 for development and 5,420,002 for test. The score remains row-weighted; the resampling unit respects within-recipe dependence.

These are conditional intervals for the saved predictions. Test intervals condition on the fitted models; OOF intervals do not capture uncertainty from refitting, overlapping CV training sets, or human model exploration. They provide a paired comparison of recorded prediction errors, not unconditional algorithm-level significance. The old mean-of-fold RMSEs (OLS 10.706, polynomial 7.218, kNN 9.424) differ from the pooled OOF scores below because averaging square roots is not the same as taking one square root after pooling.

\FloatBarrier
\section{Results}
\subsection{Paired development and test comparisons}
\begin{table}[t]
\caption{RMSE and paired differences from OLS, in MPa. Brackets are 95\% percentile intervals from 5,000 whole-mixture draws shared across models. Development uses pooled nested OOF predictions; test uses the frozen models fitted on all development data. Each block contains the course baseline. A difference interval excluding zero supports a direction of difference conditional on these predictions.}
\label{tab:main}
\centering\small
\begin{tabular}{lcc}
\toprule
Model & RMSE [95\% interval] & $\Delta$ vs. OLS [95\% interval]\\
\midrule
@@MAINROWS@@
\bottomrule
\end{tabular}
\end{table}

On development OOF predictions, polynomial regression improves on OLS by 3.480 MPa with interval $[-4.201,-2.697]$. kNN's difference is $-1.097$ MPa with interval $[-2.448,0.517]$; its point advantage does not exceed the paired uncertainty. The training-mean predictor performs worse than OLS in both development and test comparisons.

The test ordering reverses the polynomial/kNN development ordering (Table~\ref{tab:main}, Figure~\ref{fig:paired}). kNN lowers test RMSE from 9.585 to 7.206 MPa: a reduction of 2.379 MPa, or 24.8\%, with paired interval $[-3.739,-0.990]$. Polynomial RMSE is 8.464 MPa, a 1.121 MPa reduction, but its paired interval $[-4.109,1.887]$ includes zero. This result does not support a clear polynomial improvement on these test recipes, despite its strong development score. We report the disagreement without retuning.

\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=.88\linewidth,height=3.8cm,xmin=-5,xmax=2.5,ymin=.5,ymax=2.5,
ytick={1,2},yticklabels={Polynomial,kNN},xlabel={RMSE(model) $-$ RMSE(OLS), MPa},
axis lines=left,xmajorgrids,grid style={gray!15},tick label style={font=\small},
legend style={font=\scriptsize,draw=none,at={(.5,1.08)},anchor=south,legend columns=2}]
\addplot[gray,dashed,forget plot] coordinates {(0,.5) (0,2.5)};
@@FOREST@@
\end{axis}
\end{tikzpicture}
\caption{Paired RMSE differences and 95\% mixture-bootstrap intervals. Negative is better than the OLS reference at zero. Development favors polynomial regression clearly; the locked test supports the kNN difference, while polynomial's test interval crosses zero.}
\label{fig:paired}
\end{figure}

\paragraph{Error concentration.}
Five test observations at different ages of one recipe (mixture 424) account for 41.1\% of polynomial test squared error. For four of those observations, polynomial predictions are approximately 36--38 MPa above measured strength. This is a post-evaluation description of saved residuals, not a reason to remove the recipe or refit. Whole-mixture resampling makes the influence of that recipe visible as a wide polynomial interval. No batch or laboratory metadata are available to explain its origin.

\subsection{Where flexibility stops helping}
The degree curve in the early draft fell through degree three. We do not infer an optimal degree beyond the tested range. Instead, Figure~\ref{fig:flex} fixes degree three and varies regularization strength. Mean fold CV RMSE is 7.168 MPa at $\alpha=1$, 8.906 at $10^{-4}$, and 17.210 at $10^{-8}$; training RMSE falls from 5.527 to 4.268 across $1$ to $10^{-8}$. Weaker penalization eventually harms validation despite improving training fit. Very strong penalization also underfits: $\alpha=10^8$ approaches the mean predictor. Fold spread is large in the weak-penalty regime, so this curve supports an instability/overfitting explanation, not a precise universal optimum.

The fixed-$k$ development curve is lowest at $k=2$ (8.942 MPa), versus 9.116 at $k=1$ and 11.626 at $k=50$. The $k=1$ versus $k=2$ gap is small relative to fold spread. This tuning curve is distinct from the nested kNN performance estimate, and its minimum is not reported as an independent test result.

\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=.55cm},width=.46\linewidth,height=4.1cm,
tick label style={font=\scriptsize},label style={font=\small},title style={font=\small},
legend style={font=\scriptsize,draw=none,at={(.98,.98)},anchor=north east},
axis lines=left,xmode=log,ymin=0,grid=major,grid style={gray!12}]
\nextgroupplot[ymax=32,xmin=1e-8,xmax=1e8,xtick={1e-8,1e-4,1,1e4,1e8},xlabel={Degree-3 ridge penalty $\alpha$},ylabel={RMSE (MPa)},title={Penalty diagnostic}]
@@PENPLOT@@
\nextgroupplot[ymax=16,xmin=.018,xmax=1.12,xtick={.02,.1,.5,1},xticklabels={$1/50$,$1/10$,$1/2$,$1$},xlabel={kNN flexibility $1/k$},title={Fixed-$k$ diagnostic}]
@@KNNPLOT@@
\end{groupplot}
\end{tikzpicture}
\caption{Training and mean fold CV RMSE on development recipes. Blue bands are $\pm$ one sample fold SD, not confidence intervals. The dotted horizontal line is OLS mean CV RMSE. Left: weaker regularization (moving left) eventually increases validation error; very large penalties also underfit. Right: local averaging has a shallow minimum at $k=2$. Both are selection diagnostics, not test-based tuning.}
\label{fig:flex}
\end{figure}

\FloatBarrier
\section{Recipe proximity and sensitivity}
\paragraph{Near-neighbor audit.}
For every outer validation row, we find its nearest outer-training neighbor using only the seven ingredient quantities, excluding age and response. Distances are Euclidean after scaling by the seven training-fold standard deviations. No exact or $\le 0.001$-distance neighbor occurs. There are 8/810 rows (8 recipes; 1.0\%) at distance $\le0.01$, 124/810 (95 recipes; 15.3\%) at $\le0.05$, and 172/810 (143 recipes; 21.2\%) at $\le0.1$. The median minimum distance is 0.564; the minimum is 0.00657. In raw units, no validation row has a training recipe within 0.1 kg/m$^3$ in every ingredient, while 168 have one within 1 kg/m$^3$ in all seven.

These counts do not establish a causal explanation for small $k$. Almost-zero recipes are rare at the strict threshold, so we cannot attribute $k=1$ or 2 mainly to duplicate leakage. Broader ingredient overlap is substantial and can support local interpolation; the seven-ingredient audit also omits age, which kNN uses when predicting. The defensible claim is generalization to different \emph{recorded recipe tuples} drawn from this setting, not to recipes far from training support or to unseen laboratories.

\paragraph{Stricter grouping, development only.}
We connect recipe IDs when every ingredient differs by at most 1 kg/m$^3$ and keep each connected component together. This outcome-blind definition merges the 342 development recipe IDs into 268 components. A new grouped five-fold development split holds whole components out, with assertions that no cross-fold recipe pair meets the tolerance. OLS, degree-three ridge $\alpha=1$, and kNN $k=2$ are fixed; this is a sensitivity check, not a new tuning search or a replacement test. Bootstrap draws now resample the 268 components (seed 5,420,101).

\begin{table}[t]
\caption{Development sensitivity with 1 kg/m$^3$ ingredient-neighborhood components kept together. Pooled OOF RMSE and paired 95\% component-bootstrap intervals; units are MPa. Model specifications are fixed, and the test set is unused. New folds change the learning task, so this is not an isolated causal estimate of rounding effects.}
\label{tab:sensitivity}
\centering\small
\begin{tabular}{lcc}
\toprule
Model & RMSE [95\% interval] & $\Delta$ vs. OLS [95\% interval]\\
\midrule
@@SENSROWS@@
\bottomrule
\end{tabular}
\end{table}

With these stricter components, polynomial regression remains below OLS throughout its paired interval. kNN's difference remains inconclusive (Table~\ref{tab:sensitivity}). This reinforces caution about treating the small-$k$ choice as broadly transferable. Because both group structure and folds change, and the primary nested procedures differ from the fixed sensitivity fits, we do not interpret their numerical gap as the causal impact of near duplicates.

\FloatBarrier
\section{Limitations and conclusion}
The main intervals condition on one frozen model fit or a set of OOF fits. They omit retraining variability, selection across many human decisions, and dependence between different but nearby recipes. Bootstrap percentiles from 86 test mixtures can be sensitive to influential recipes, as seen for the polynomial model. Exact grouping protects repeated ages, but neither exact nor tolerance-based ingredients recover unknown batch, plant, laboratory, or material-source effects. The row-weighted metric gives more influence to mixtures measured at more ages; alternative mixture-weighted metrics would answer a different question. No claim is causal, and no external-domain performance has been measured.

The original question now has a measured answer: on the single held-out-recipe test, kNN reduces RMSE relative to OLS by 2.379 MPa with a paired interval excluding zero, while polynomial's 1.121 MPa reduction is uncertain. Flexibility helps only with control: the degree-three model's validation error turns upward under sufficiently weak ridge regularization, and kNN's development minimum is shallow. The degree optimum outside 1--3 remains unknown. These findings support careful regression comparison for new recorded mixtures, with explicit uncertainty and limited extrapolation claims.

\clearpage
\section*{Acknowledgements, responsibilities, and AI use}
Project responsibilities follow the proposal: Yujun Liu---data and split specification; Kuanrong Li---linear and polynomial comparisons; Yuanrui Wu---kNN, uncertainty, and figures. All members are responsible for interpretation and the submitted manuscript.

We used OpenAI Codex for code generation, experiment execution and debugging, literature lookup, numerical checks, figures, and manuscript drafting. The authors retain responsibility for reviewing the analysis, references, and claims.

\paragraph{Code availability.} @@CODETEXT@@

\begin{thebibliography}{4}
\bibitem{uci} I. Yeh. \emph{Concrete Compressive Strength} [Dataset]. UCI Machine Learning Repository, 1998. \url{https://doi.org/10.24432/C5PK67}.
\bibitem{roberts} D. R. Roberts et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. \emph{Ecography}, 40:913--929, 2017. \url{https://doi.org/10.1111/ecog.02881}.
\bibitem{bengio} Y. Bengio and Y. Grandvalet. No unbiased estimator of the variance of K-fold cross-validation. \emph{Journal of Machine Learning Research}, 5:1089--1105, 2004. \url{https://jmlr.org/papers/v5/grandvalet04a.html}.
\bibitem{sklearn} F. Pedregosa et al. Scikit-learn: Machine learning in Python. \emph{Journal of Machine Learning Research}, 12:2825--2830, 2011. \url{https://jmlr.org/papers/v12/pedregosa11a.html}.
\end{thebibliography}
\end{document}
'''
for key,val in [('MAINROWS',main_rows),('FOREST',forest),('PENPLOT',pen_plot),('KNNPLOT',knn_plot),('SENSROWS',sens_rows),('CODETEXT',code_text)]:body=body.replace('@@'+key+'@@',val)
style=(MAT/'neurips_2026.sty').read_text()
tex='% Standalone source; official NeurIPS 2026 style embedded below.\n\\begin{filecontents*}[overwrite]{neurips_2026.sty}\n'+style+'\n\\end{filecontents*}\n'+body
(OUT/'draft.tex').write_text(tex,encoding='utf-8')
print('Updated standalone paper source and figures from frozen predictions.')
