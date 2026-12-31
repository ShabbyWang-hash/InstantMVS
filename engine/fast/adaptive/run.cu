#include "pyramid.cuh"
#include "differential.cuh"
#include "quadrant_bias.cuh"
#include "knot_metric.cuh"
#include "ncc.cuh"
#include "resolve_range.cuh"
#include "mixture.cuh"
#include "../lattice/agreement.h"
#include "horizon.h"
#include "gauge.h"
#include "trajectory.h"
#include "refresh.h"
#include "axial.h"
#include "../output/prepare.cuh"
#include <fstream>
#include <sstream>
#include <limits>
namespace idpe::adaptive {
namespace refresh {
void revisit(Geometry,Tiles,Field,Field,Settings,int,bool,Plan,Runtime&);
static Plan schedule;
}
#ifdef IDPE_ANCHOR_OBSERVER
void observeAnchors(Geometry,Tiles,Field,Field,Settings,int,const std::string&);
static std::string observationDirectory;
#endif
namespace {
mixture::Plan sampling;
Settings parse(int n,char** argv,std::string& dump,resolve::Config& comparison,height::Plan& regions) {
    Settings s;
    for(int i=2;i<n;i++) {
        std::string opt=argv[i];
        auto next=[&](){if(i+1>=n)throw std::runtime_error("missing argument "+opt);return argv[++i];};
        if(opt=="--start")s.start=std::stoi(next());
        else if(opt=="--refresh-step")refresh::schedule.spacing=std::stoi(next());
        else if(opt=="--refresh-dense")refresh::schedule.dense=1;
        else if(opt=="--refresh-local")refresh::schedule.broadcast=0;
        else if(opt=="--region-height")regions.mode=std::stoi(next());
        else if(opt=="--region-bins")regions.bins=std::stoi(next());
        else if(opt=="--region-step")regions.step=std::stoi(next());
        else if(opt=="--region-tolerance")regions.tolerance=std::stof(next());
        else if(opt=="--mixture")sampling.rule=std::stoi(next());
        else if(opt=="--mixture-salt")sampling.salt=std::stoul(next());
        else if(opt=="--resolve-range")comparison.mode=std::stoi(next());
        else if(opt=="--resolve-levels")comparison.levels=std::stoi(next());
        else if(opt=="--resolve-views")comparison.views=std::stoi(next());
        else if(opt=="--resolve-release")comparison.release=std::stoi(next());
        else if(opt=="--resolve-seed")comparison.seed=std::stoul(next());
        else if(opt=="--jet")s.jet=std::stoi(next());
        else if(opt=="--jet-stride")s.jetStride=std::stoi(next());
        else if(opt=="--jet-source")s.jetSource=std::stoi(next());
        else if(opt=="--jet-steps")s.jetSteps=std::stoi(next());
        else if(opt=="--jet-width")s.jetWidth=std::stof(next());
        else if(opt=="--jet-amount")s.jetAmount=std::stof(next());
        else if(opt=="--jet-ridge")s.jetRidge=std::stof(next());
        else if(opt=="--tree")s.tree.depth=std::stoi(next());
        else if(opt=="--tree-start")s.tree.start=std::stoi(next());
        else if(opt=="--tree-fit")s.tree.method=std::stoi(next());
        else if(opt=="--tree-iterations")s.tree.iterations=std::stoi(next());
        else if(opt=="--tree-views")s.tree.views=std::stoi(next());
        else if(opt=="--tree-rate")s.tree.threshold=std::stof(next());
        else if(opt=="--tree-spread")s.tree.spread=std::stof(next());
        else if(opt=="--tree-radius")s.tree.radius=std::stof(next());
        else if(opt=="--tree-step")s.tree.step=std::stof(next());
        else if(opt=="--tree-relief")s.tree.relief=std::stoi(next());
        else if(opt=="--tree-prior")s.tree.prior=std::stof(next());
        else if(opt=="--tree-split")s.tree.subdivide=std::stoi(next());
        else if(opt=="--tree-strict")s.tree.strict=std::stoi(next());
        else if(opt=="--image-floor")s.imageFloor=std::stoi(next());
        else if(opt=="--read-step")s.readStep=std::stoi(next());
        else if(opt=="--knots")s.knots=std::stoi(next());
        else if(opt=="--knot-rule")s.knotRule=std::stoi(next());
        else if(opt=="--knot-extent")s.knotExtent=std::stoi(next());
        else if(opt=="--levels"){
            std::stringstream line(next());
            std::string field;
            int j=0;
            while(std::getline(line,field,',')){
                if(j>=7) throw std::runtime_error("at most seven levels, finest first");
                s.levels[j++]=std::stoi(field);
            }
        }
        else if(opt=="--core")s.core.passes=std::stoi(next());
        else if(opt=="--core-first")s.core.first=std::stoi(next());
        else if(opt=="--core-rounds")s.core.rounds=std::stoi(next());
        else if(opt=="--core-linear")s.core.linear=true;
        else if(opt=="--core-rows")s.core.rows=true;
        else if(opt=="--tensor")s.tensor=std::stoi(next());
        else if(opt=="--tensor-level")s.tensorLevel=std::stoi(next());
        else if(opt=="--tensor-views")s.tensorViews=std::stoi(next());
        else if(opt=="--tensor-patches")s.tensorPatches=std::stoi(next());
        else if(opt=="--tensor-rounds")s.tensorRounds=std::stoi(next());
        else if(opt=="--tensor-order")s.tensorOrder=std::stoi(next());
        else if(opt=="--tensor-finalists")s.tensorFinalists=std::stoi(next());
        else if(opt=="--tensor-margin")s.tensorMargin=std::stof(next());
        else if(opt=="--shared")s.sharedMode=std::stoi(next());
        else if(opt=="--shared-luma")s.sharedLuma=std::stoi(next());
        else if(opt=="--shared-anchors")s.sharedAnchors=std::stoi(next());
        else if(opt=="--shared-layout")s.sharedLayout=std::stoi(next());
        else if(opt=="--shared-level")s.sharedLevel=std::stoi(next());
        else if(opt=="--shared-planes")s.sharedPlanes=std::stoi(next());
        else if(opt=="--shared-views")s.sharedViews=std::stoi(next());
        else if(opt=="--shared-rounds")s.sharedRounds=std::stoi(next());
        else if(opt=="--shared-margin")s.sharedMargin=std::stof(next());
        else if(opt=="--relax")s.relaxMode=std::stoi(next());
        else if(opt=="--relax-level")s.relaxLevel=std::stoi(next());
        else if(opt=="--relax-bands")s.relaxBands=std::stoi(next());
        else if(opt=="--relax-sigma")s.relaxSigma=std::stof(next());
        else if(opt=="--relax-data")s.relaxData=std::stof(next());
        else if(opt=="--relax-normal")s.relaxNormal=std::stof(next());
        else if(opt=="--curve")s.curveMode=std::stoi(next());
        else if(opt=="--curve-level")s.curveLevel=std::stoi(next());
        else if(opt=="--curve-views")s.curveViews=std::stoi(next());
        else if(opt=="--curve-patch")s.curvePatch=std::stoi(next());
        else if(opt=="--curve-power")s.curvePower=std::stof(next());
        else if(opt=="--curve-pitch")s.curvePitch=std::stof(next());
        else if(opt=="--curve-geo")s.curveGeo=std::stof(next());
        else if(opt=="--curve-prior")s.curvePrior=std::stof(next());
        else if(opt=="--rival")s.rival=std::stoi(next());
        else if(opt=="--rival-level")s.rivalLevel=std::stoi(next());
        else if(opt=="--rival-sweep")s.rivalSweep=std::stoi(next());
        else if(opt=="--rival-weight")s.rivalWeight=std::stof(next());
        else if(opt=="--fractional")s.rule.fraction=std::stof(next());
        else if(opt=="--fuse-normal")s.rule.normal=std::stof(next());
        else if(opt=="--fuse-sharpness")s.rule.sharpness=std::stof(next());
        else if(opt=="--fuse-depth")s.rule.combine=std::stof(next());
        else if(opt=="--sight")s.sight=std::stoi(next());
        else if(opt=="--sight-grid")s.sightGrid=std::stoi(next());
        else if(opt=="--bound-fusion")s.boundFusion=true;
        else if(opt=="--float-images")s.floatImages=true;
        else if(opt=="--samples")s.samples=std::stoi(next());
        else if(opt=="--gauge")s.gauge=true;
        else if(opt=="--normal-prior")s.normalPrior=std::stof(next());
        else if(opt=="--mode-open")s.modeOpen=true;
        else if(opt=="--mode-seeds")s.modeSeeds=std::stoi(next());
        else if(opt=="--normal-shape")s.normalShape=std::stoi(next());
        else if(opt=="--normal-models")s.normalModels=std::stof(next());
        else if(opt=="--normal-jitter")s.normalJitter=std::stof(next());
        else if(opt=="--motion-prior")s.motionPrior=std::stof(next());
        else if(opt=="--motion-ridge")s.motionRidge=std::stof(next());
        else if(opt=="--motion-exponent")s.motionExponent=std::stof(next());
        else if(opt=="--orient")s.orient=std::stoi(next());
        else if(opt=="--contrast-bins")s.contrastBins=std::stoi(next());
        else if(opt=="--contrast-level")s.contrastLevel=std::stoi(next());
        else if(opt=="--contrast-warp")s.contrastWarp=true;
        else if(opt=="--contrast-min")s.contrastMin=std::stof(next());
        else if(opt=="--contrast-gain")s.contrastGain=std::stof(next());
        else if(opt=="--contrast-cost")s.contrastCost=std::stof(next());
        else if(opt=="--sweep")s.sweep=std::stoi(next());
        else if(opt=="--smooth")s.smooth=std::stof(next());
        else if(opt=="--sources")s.sources=std::stoi(next());
        else if(opt=="--patch")s.patch=std::stoi(next());
        else if(opt=="--anchor-fit")s.anchorFit=std::stoi(next());
        else if(opt=="--anchor-foot")s.anchorFoot=std::stoi(next());
        else if(opt=="--anchor-pack")s.anchorPack=true;
        else if(opt=="--anchor")s.anchor=std::stoi(next());
        else if(opt=="--anchor-level")s.anchorLevel=std::stoi(next());
        else if(opt=="--anchor-space")s.anchorSpace=std::stoi(next());
        else if(opt=="--anchor-tol")s.anchorTol=std::stof(next());
        else if(opt=="--anchor-bias")s.anchorBias=std::stof(next());
        else if(opt=="--weak-level")s.weakLevel=std::stoi(next());
        else if(opt=="--weak-trials")s.weakTrials=std::stoi(next());
        else if(opt=="--weak-patches")s.weakPatches=std::stoi(next());
        else if(opt=="--weak-rounds")s.weakRounds=std::stoi(next());
        else if(opt=="--probe-radius")s.probeRadius=std::stoi(next());
        else if(opt=="--refine")s.refine=std::stoi(next());
        else if(opt=="--fine-views")s.fineViews=std::stoi(next());
        else if(opt=="--fine-search")s.fineSearch=std::stoi(next());
        else if(opt=="--finish")s.finish=std::stoi(next());
        else if(opt=="--finish-level")s.finishLevel=std::stoi(next());
        else if(opt=="--partners")s.partners=std::stoi(next());
        else if(opt=="--fine-space")s.fineSpace=std::stoi(next());
        else if(opt=="--context")s.context=std::stof(next());
        else if(opt=="--context-step")s.contextStep=std::stoi(next());
        else if(opt=="--contrast")s.contrast=std::stof(next());
        else if(opt=="--lean")s.lean=std::stoi(next());
        else if(opt=="--children")s.children=std::stoi(next());
        else if(opt=="--threads")s.threads=std::stoi(next());
        else if(opt=="--randomize"){
            auto ns=std::chrono::high_resolution_clock::now().time_since_epoch().count();
            s.seed=unsigned(ns)^unsigned(ns>>32);
        }
        else if(opt=="--seed")s.seed=std::stoul(next());
        else if(opt=="--visibility")s.visibility=std::stof(next());
        else if(opt=="--geometry")s.geometry=std::stof(next());
        else if(opt=="--confidence")s.confidence=std::stof(next());
        else if(opt=="--tilt")s.tilt=std::stof(next());
        else if(opt=="--prior")s.prior=std::stof(next());
        else if(opt=="--direct")s.ordered=false;
        else if(opt=="--correct")s.correction=true;
        else if(opt=="--writer")s.writer=std::stoi(next());
        else if(opt=="--ownership")s.ownership=std::stoi(next());
        else if(opt=="--fuse-views")s.fuseViews=std::stoi(next());
        else if(opt=="--min-views")s.minViews=std::stoi(next());
        else if(opt=="--coherence")s.coherence=std::stoi(next());
        else if(opt=="--similar")s.similar=std::stof(next());
        else if(opt=="--pixel-gate")s.pixelGate=std::stof(next());
        else if(opt=="--depth-gate")s.depthGate=std::stof(next());
        else if(opt=="--normal-gate")s.normalGate=std::stof(next());
        else if(opt=="--vote-gate")s.voteGate=std::stof(next());
        else if(opt=="--support")s.support=std::stoi(next());
        else if(opt=="--support-views")s.supportViews=std::stoi(next());
        else if(opt=="--support-score")s.supportScore=std::stof(next());
        else if(opt=="--support-level")s.supportLevel=std::stoi(next());
        else if(opt=="--foreshorten")s.foreshorten=std::stoi(next());
        else if(opt=="--foreshorten-min")s.foreshortenMin=std::stof(next());
        else if(opt=="--witness")s.witness=std::stoi(next());
        else if(opt=="--witness-set")s.witnessSet=std::stoi(next());
        else if(opt=="--witness-width")s.witnessWidth=std::stof(next());
        else if(opt=="--witness-min")s.witnessMin=std::stof(next());
        else if(opt=="--relief")s.relief=std::stoi(next());
        else if(opt=="--relief-step")s.reliefStep=std::stof(next());
        else if(opt=="--relief-size")s.reliefSize=std::stof(next());
        else if(opt=="--relief-mix")s.reliefMix=std::stof(next());
        else if(opt=="--relief-prior")s.reliefPrior=std::stof(next());
        else if(opt=="--relief-cut")s.reliefCut=std::stof(next());
        else if(opt=="--grid-side")s.gridSide=std::stoi(next());
        else if(opt=="--grid-pitch")s.gridPitch=std::stof(next());
        else if(opt=="--grid-width")s.gridWidth=std::stof(next());
        else if(opt=="--grid-weight")s.gridWeight=std::stof(next());
        else if(opt=="--free-terrain")s.freeTerrain=true;
        else if(opt=="--envelope")s.envelope=std::stof(next());
        else if(opt=="--clearance")s.clearance=std::stof(next());
        else if(opt=="--histogram")s.histogram=std::stof(next());
        else if(opt=="--color-prior")s.colorPrior=std::stof(next());
        else if(opt=="--color-gate")s.colorGate=std::stof(next());
        else if(opt=="--appearance")s.appearance=std::stof(next());
        else if(opt=="--review")s.review=std::stoi(next());
        else if(opt=="--review-views")s.reviewViews=std::stoi(next());
        else if(opt=="--review-wide")s.reviewWide=std::stof(next());
        else if(opt=="--tile-check")s.tileCheck=std::stoi(next());
        else if(opt=="--tiles")s.tileMode=std::stoi(next());
        else if(opt=="--tile-size")s.tileSize=std::stoi(next());
        else if(opt=="--tile-levels")s.tileLevels=std::stoi(next());
        else if(opt=="--tile-level")s.tileLevel=std::stoi(next());
        else if(opt=="--tile-tol")s.tileTol=std::stof(next());
        else if(opt=="--tile-min")s.tileMin=std::stof(next());
        else if(opt=="--tile-bias")s.tileBias=std::stof(next());
        else if(opt=="--transfer")s.transfer=std::stoi(next());
        else if(opt=="--transfer-rounds")s.transferRounds=std::stoi(next());
        else if(opt=="--transfer-level")s.transferLevel=std::stoi(next());
        else if(opt=="--transfer-score")s.transferScore=std::stof(next());
        else if(opt=="--polish")s.polish=std::stoi(next());
        else if(opt=="--polish-level")s.polishLevel=std::stoi(next());
        else if(opt=="--polish-views")s.polishViews=std::stoi(next());
        else if(opt=="--polish-space")s.polishSpace=std::stoi(next());
        else if(opt=="--polish-steps")s.polishSteps=std::stoi(next());
        else if(opt=="--polish-prior")s.polishPrior=std::stof(next());
        else if(opt=="--local")s.local=std::stoi(next());
        else if(opt=="--local-level")s.localLevel=std::stoi(next());
        else if(opt=="--local-radius")s.localRadius=std::stoi(next());
        else if(opt=="--local-width")s.localWidth=std::stof(next());
        else if(opt=="--challenge")s.challenge=std::stoi(next());
        else if(opt=="--challenge-step")s.challengeStep=std::stoi(next());
        else if(opt=="--challenge-margin")s.challengeMargin=std::stof(next());
        else if(opt=="--challenge-band")s.challengeBand=std::stof(next());
        else if(opt=="--peak-wide")s.peakWide=std::stoi(next());
        else if(opt=="--peak-beta")s.peakBeta=std::stof(next());
        else if(opt=="--peaks")s.peaks=std::stoi(next());
        else if(opt=="--peak-views")s.peakViews=std::stoi(next());
        else if(opt=="--peak-step")s.peakStep=std::stoi(next());
        else if(opt=="--peak-space")s.peakSpace=std::stoi(next());
        else if(opt=="--peak-rounds")s.peakRounds=std::stoi(next());
        else if(opt=="--peak-mix")s.peakMix=std::stof(next());
        else if(opt=="--peak-pitch")s.peakPitch=std::stof(next());
        else if(opt=="--peak-prior")s.peakPrior=std::stof(next());
        else if(opt=="--peak-band")s.peakBand=std::stof(next());
        else if(opt=="--optics")s.optics=std::stoi(next());
        else if(opt=="--length-prior")s.lengthPrior=std::stof(next());
        else if(opt=="--network")s.network=std::stof(next());
        else if(opt=="--network-prior")s.networkPrior=std::stof(next());
        else if(opt=="--calibrate")s.calibrate=std::stoi(next());
        else if(opt=="--calibrate-level")s.calibrateLevel=std::stoi(next());
        else if(opt=="--calibrate-views")s.calibrateViews=std::stoi(next());
        else if(opt=="--calibrate-stride")s.calibrateStride=std::stoi(next());
        else if(opt=="--calibrate-min")s.calibrateMin=std::stoi(next());
        else if(opt=="--calibrate-gain")s.calibrateGain=std::stof(next());
        else if(opt=="--calibrate-range")s.calibrateRange=std::stof(next());
        else if(opt=="--calibrate-transfer")s.calibrateTransfer=std::stof(next());
        else if(opt=="--flow")s.flow=std::stoi(next());
        else if(opt=="--flow-rounds")s.flowRounds=std::stoi(next());
        else if(opt=="--flow-pitch")s.flowPitch=std::stof(next());
        else if(opt=="--flow-prior")s.flowPrior=std::stof(next());
        else if(opt=="--flow-cut")s.flowCut=std::stof(next());
        else if(opt=="--flow-amount")s.flowAmount=std::stof(next());
        else if(opt=="--atlas")s.atlas=std::stoi(next());
        else if(opt=="--atlas-stride")s.atlasStride=std::stoi(next());
        else if(opt=="--atlas-scale")s.atlasScale=std::stof(next());
        else if(opt=="--atlas-prior")s.atlasPrior=std::stof(next());
        else if(opt=="--atlas-gate")s.atlasGate=std::stof(next());
        else if(opt=="--atlas-amount")s.atlasAmount=std::stof(next());
        else if(opt=="--surface-evidence")s.surfaceEvidence=std::stoi(next());
        else if(opt=="--surface-weight")s.surfaceWeight=std::stof(next());
        else if(opt=="--surface-candidates")s.surfaceCandidates=std::stoi(next());
        else if(opt=="--band")s.band=std::stoi(next());
        else if(opt=="--band-scalar")s.bandScalar=true;
        else if(opt=="--band-views")s.bandViews=std::stoi(next());
        else if(opt=="--band-min")s.bandMin=std::stoi(next());
        else if(opt=="--band-policy")s.bandPolicy=std::stoi(next());
        else if(opt=="--band-peak")s.bandPeak=std::stof(next());
        else if(opt=="--band-offset")s.bandOffset=std::stof(next());
        else if(opt=="--band-margin")s.bandMargin=std::stof(next());
        else if(opt=="--band-floor")s.bandFloor=std::stof(next());
        else if(opt=="--models")s.models=std::stoi(next());
        else if(opt=="--model-level")s.modelLevel=std::stoi(next());
        else if(opt=="--tie-views")s.tieViews=std::stoi(next());
        else if(opt=="--pool")s.poolSize=std::stoi(next());
        else if(opt=="--proposals")s.proposals=std::stoi(next());
        else if(opt=="--tests")s.tests=std::stoi(next());
        else if(opt=="--consensus")s.consensus=std::stoi(next());
        else if(opt=="--distance")s.distance=std::stof(next());
        else if(opt=="--gate")s.gate=std::stof(next());
        else if(opt=="--model-cost")s.modelCost=std::stof(next());
        else if(opt=="--hold")s.hold=true;
        else if(opt=="--profile")s.profile=true;
        else if(opt=="--verify")s.verify=true;
        else if(opt=="--dump")dump=next();
        else throw std::runtime_error("unknown argument "+opt);
    }
    for(int i:s.levels)if(i<0 || i>60)throw std::runtime_error("invalid iterations");
    auto a=s.tree;
    if((s.jet!=0 && s.jet!=1 && s.jet!=3 && s.jet!=6) ||
       (s.jet && (!s.models || s.atlas || s.support)) || s.jetStride<1 || s.jetStride>64 ||
       s.jetSource<0 || s.jetSource>3 || s.jetSteps<1 || s.jetSteps>12 ||
       !(s.jetWidth>0 && s.jetWidth<=10) || !(s.jetAmount>=0 && s.jetAmount<=2) ||
       !(s.jetRidge>=1.e-7f && s.jetRidge<=1.f))
        throw std::runtime_error("invalid quadratic surface options");
    if(a.depth<0||a.depth>5||(a.depth && (a.start<0||a.start>=s.knots))||
       a.method<1||a.method>3||a.iterations<0||a.iterations>8||
       !(a.views==1||a.views==2||a.views==4||a.views==8)||!(a.threshold>=0 && a.threshold<=1.e6f)||
       !(a.spread>=0 && a.spread<=2)||!(a.radius>=0 && a.radius<=.5f)||
       !(a.step>=0 && a.step<=1.5f)||a.strict<0||a.strict>2)
        throw std::runtime_error("invalid plane hierarchy");
    if(a.relief<0||a.relief>3||a.subdivide<0||a.subdivide>1||
       ((a.relief||a.subdivide)&&!a.depth)||(a.relief && (a.views<4||!a.iterations))||
       !(a.prior>1.e-7f && a.prior<=1000))
        throw std::runtime_error("invalid tree relief configuration");
    if(s.knots<0 || s.knots>s.start || s.knotRule<1 || s.knotRule>6 || s.knotExtent<0 || s.knotExtent>2)
        throw std::runtime_error("invalid knot spacing, extent or rule");
    if(s.imageFloor<0||s.imageFloor>s.knots||s.readStep<1||s.readStep>(1<<s.knots)||
       (s.readStep&(s.readStep-1)))
        throw std::runtime_error("invalid image floor or tile size");
    if(s.knots && (s.context || s.calibrate || s.rival || s.review || s.peaks || s.models || s.support ||
       s.local || s.curveMode || s.tileMode || s.sharedMode || s.tensor || s.polish || s.relaxMode ||
       (s.transfer && s.transferLevel<s.knots)))
        throw std::runtime_error("sparse refinement requires fixed calibrated views and grid-compatible passes");
    if(s.core.passes<0 || s.core.passes>4 || s.core.first<0 || s.core.first>4 ||
       (s.core.first && !s.core.passes) || s.core.rounds<1 || s.core.rounds>6)
        throw std::runtime_error("invalid DPE initial pass schedule");
    if(s.start<0 || s.start>6 || s.sources<1 || s.sources>8 || s.samples<1 || s.samples>512 ||
       (s.patch!=3 && s.patch!=5 && s.patch!=6) || s.probeRadius<2 || s.probeRadius>60 ||
       s.anchorFit<0 || s.anchorFit>2 || s.anchorFoot<0 || s.anchorFoot>4 || ((s.anchorFit||s.anchorFoot)&&!s.anchor) ||
       s.anchor<0 || s.anchor>3 || s.anchorLevel<0 || (s.anchor && s.anchorLevel>s.start) ||
       s.anchorSpace<1 || s.anchorSpace>10 || !(s.anchorTol>0 && s.anchorTol<.5f && s.anchorBias>=0 && s.anchorBias<2.f) ||
       s.weakLevel<0 || s.weakTrials<0 || s.weakPatches<0 || s.weakPatches>12 || s.weakRounds<0 ||
       !s.rule.valid(s.boundFusion,s.ordered) || s.sight<0 || s.sight>8 || (s.sight && !s.ordered) || s.sightGrid<2 || s.sightGrid>32 ||
       s.finish<0 || s.finish>4 || s.finishLevel<0 || s.finishLevel>6 || s.partners<0 || s.partners>3 ||
       (s.lean>=0 && s.finish!=0) ||
       s.refine<0 || s.fineViews<1 || s.fineViews>8 || s.fineSearch<0 || s.fineSpace<1 ||
       s.ownership<0 || s.ownership>3 || s.writer<0 || s.writer>6 || (s.writer>3 && !s.ordered) ||
       s.fuseViews<1 || s.fuseViews>31 || s.minViews<1 || s.minViews>s.fuseViews ||
       s.coherence<0 || s.coherence>8 || !(s.pixelGate>0 && s.depthGate>0 &&
       s.normalGate>=-1.f && s.normalGate<=1.f && s.voteGate>=0 && s.similar>0) ||
       s.foreshorten<0 || s.foreshorten>4 || (s.foreshorten && !s.witness) ||
       !(s.foreshortenMin>0 && s.foreshortenMin<1) ||
       s.witness<0 || s.witness>5 || s.witnessSet<1 || s.witnessSet>3 ||
       (s.witness && (!s.support && !s.models)) ||
       (s.witness && s.support && s.models && s.supportLevel!=s.modelLevel) ||
       !(s.witnessWidth>0 && s.witnessWidth<10 && s.witnessMin>=0 && s.witnessMin<=9) ||
       s.relief<0 || s.relief>4 || (s.relief && s.support<3) ||
       !(s.reliefStep>0 && s.reliefStep<=.05f && s.reliefSize>0 && s.reliefSize<2 && s.reliefMix>=0 && s.reliefMix<=1.5f) ||
       !(s.reliefPrior>=0 && s.reliefPrior<2 && s.reliefCut>=0 && s.reliefCut<1) ||
       s.gridSide<32 || s.gridSide>2048 || !(s.gridPitch>0 && s.gridWidth>0 && s.gridWeight>0) ||
       (s.contrastBins && s.contrastBins!=128 && s.contrastBins!=256 && s.contrastBins!=512 && s.contrastBins!=1024) ||
       s.contrastLevel<0 || (s.contrastBins && s.contrastLevel>s.start) ||
       !(s.contrastMin>=0 && s.contrastMin<=224 && s.contrastGain>=0 && s.contrastGain<=1 &&
         s.contrastCost>=0 && s.contrastCost<=1) ||
       (s.sweep && (s.core.passes || (s.sweep!=64 && s.sweep!=128 && s.sweep!=256 && s.sweep!=512))) ||
       !(s.normalPrior>=0 && s.normalPrior<=1 && s.normalModels>=0 && s.normalModels<=1 && s.normalJitter>=0 && s.normalJitter<=.5f) ||
       s.modeSeeds<0 || s.modeSeeds>s.proposals || (s.modeSeeds && !s.models) ||
       s.normalShape<0 || s.normalShape>2 || (s.normalPrior>0 && s.orient!=1) || (s.normalModels>0 && !s.models) ||
       !(s.motionPrior>=0 && s.motionPrior<=1 && s.motionRidge>=1e-6f && s.motionRidge<=1 &&
         s.motionExponent>=.05f && s.motionExponent<=1) || (s.motionPrior>0 && s.orient!=1) ||
       (s.gauge && !s.ordered) || s.orient<0 || s.orient>3 || !(s.smooth>0 && s.smooth<=8.f) ||
       s.tensor<0 || s.tensor>3 || s.tensorLevel<0 || (s.tensor && s.tensorLevel>s.start) ||
       s.tensorViews<1 || s.tensorViews>8 || s.tensorPatches<2 || s.tensorPatches>8 ||
       s.tensorOrder<0 || s.tensorOrder>2 || (s.tensorOrder==2 && s.tensorViews>4) ||
       s.tensorFinalists<1 || s.tensorFinalists>3 ||
       s.tensorRounds<1 || s.tensorRounds>8 || !(s.tensorMargin>=0 && s.tensorMargin<=1) ||
       s.sharedLuma<0 || s.sharedLuma>4 || (s.sharedLuma && (s.sharedMode!=3 || (s.sharedLayout!=0 && s.sharedLayout!=2))) ||
       (s.sharedAnchors!=2 && (s.sharedAnchors!=8 || !s.sharedLuma)) ||
       s.sharedLayout<0 || s.sharedLayout>3 || (s.sharedLayout>0 && s.sharedMode==0) ||
       s.sharedMode<0 || s.sharedMode>5 || s.sharedLevel<0 || (s.sharedMode && s.sharedLevel>s.start) ||
       s.sharedPlanes<1 || s.sharedPlanes>16 || s.sharedViews<1 || s.sharedViews>8 ||
       s.sharedRounds<1 || s.sharedRounds>8 || !(s.sharedMargin>=-.2f && s.sharedMargin<=1) ||
       s.relaxMode<0 || s.relaxMode>4 || s.relaxLevel<1 || (s.relaxMode && s.relaxLevel>s.start) ||
       s.relaxBands<1 || s.relaxBands>6 || !(s.relaxSigma>.01f && s.relaxSigma<128 && s.relaxData>=0 &&
         s.relaxData<=100 && s.relaxNormal>=0 && s.relaxNormal<=100) ||
       s.curveMode<0 || s.curveMode>4 || s.curveLevel<1 || (s.curveMode && s.curveLevel>s.start) ||
       s.curveViews<1 || s.curveViews>4 || (s.curvePatch!=3 && s.curvePatch!=5 && s.curvePatch!=6) ||
       !(s.curvePower>0 && s.curvePower<=8 && s.curvePitch>0 && s.curvePitch<=4 &&
         s.curveGeo>=0 && s.curveGeo<=4 && s.curvePrior>=0 && s.curvePrior<=1) ||
       s.rival<0 || s.rival>4 || s.rivalLevel<1 || (s.rival && s.rivalLevel>s.start) ||
       (s.rivalSweep && s.rivalSweep!=64 && s.rivalSweep!=128 && s.rivalSweep!=256 && s.rivalSweep!=512) ||
       !(s.rivalWeight>=0 && s.rivalWeight<=10) ||
       s.review<0 || s.review>3 || s.reviewViews<1 || s.reviewViews>8 ||
       (s.review && s.start<2) || !(s.reviewWide>=0) ||
       s.tileCheck<0 || s.tileCheck>2 || s.tileMode<0 || s.tileMode>3 || (s.tileMode && s.tileLevel>s.start) || s.tileLevel<0 ||
       s.tileSize<4 || s.tileSize>128 || s.tileLevels<1 || s.tileLevels>4 ||
       !(s.tileTol>0 && s.tileTol<10 && s.tileMin>=0 && s.tileMin<1 && s.tileBias>=0 && s.tileBias<3) ||
       s.transfer<0 || s.transfer>3 || (s.transfer && s.transferLevel>s.start) ||
       s.transferLevel<0 || s.transferRounds<1 || s.transferRounds>8 || !(s.transferScore>=0 && s.transferScore<=2) ||
       s.polish<0 || s.polish>3 || s.polishLevel<0 || (s.polish && s.polishLevel>s.start) ||
       s.polishViews<1 || s.polishViews>8 || s.polishSpace<1 || s.polishSpace>4 ||
       s.polishSteps<1 || s.polishSteps>12 || !(s.polishPrior>=0 && s.polishPrior<=100) ||
       s.local<0 || s.local>3 || s.localLevel<0 || (s.local && s.localLevel>s.start) ||
       s.localRadius<4 || s.localRadius>256 || !(s.localWidth>0) ||
       s.support<0 || s.support>4 || s.supportViews<1 || s.supportViews>s.tieViews ||
       s.supportLevel<0 || (s.support && s.supportLevel>s.start) || !(s.supportScore>0.f) ||
       s.challenge<0 || s.challenge>4 || (s.challenge && (!s.models || s.support)) ||
       s.challengeStep<1 || s.challengeStep>8 || !(s.challengeMargin>=0 && s.challengeMargin<1) ||
       !(s.challengeBand>0 && s.challengeBand<1) ||
       !(s.peakBeta>=.01f && s.peakBeta<=2) || s.peakWide<3 || s.peakWide>4 ||
       s.peaks<0 || s.peaks>9 || s.peakViews<1 || s.peakViews>31 || s.peakStep<2 || s.peakStep>16 ||
       s.peakSpace<1 || s.peakSpace>4 || s.peakRounds<1 || s.peakRounds>5 || !(s.peakMix>0.f && s.peakMix<=1.5f) ||
       !(s.peakPitch>.1f && s.peakPitch<=4 && s.peakPrior>0 && s.peakPrior<=1 && s.peakBand>.1f && s.peakBand<=64) ||
       !(s.network>=0 && s.network<=1 && s.networkPrior>=.01f && s.networkPrior<=1.e4f) ||
       s.optics<0 || s.optics>6 || !(s.lengthPrior>=0 && s.lengthPrior<=1e6f) ||
       (s.optics && (s.calibrate<4 || s.network<=0)) || (s.lengthPrior>0 && s.network<=0) ||
       (s.network>0 && s.calibrate<2) ||
       s.calibrate<0 || s.calibrate>6 || s.calibrateLevel<0 || (s.calibrate && s.calibrate<4 && s.calibrateLevel>s.start) ||
       s.calibrateViews<1 || s.calibrateViews>31 || s.calibrateStride<16 || s.calibrateStride>256 || s.calibrateMin<12 ||
       !(s.calibrateRange>=0 && s.calibrateRange<=100 && s.calibrateGain>=0 && s.calibrateGain<1 && s.calibrateTransfer>=0 && s.calibrateTransfer<=1) ||
       s.flow<0 || s.flow>5 || (s.flow && !(s.atlas&2)) || s.flowRounds<1 || s.flowRounds>6 ||
       !(s.flowPitch>0 && s.flowPitch<=48 && s.flowPrior>0 && s.flowPrior<5 &&
         s.flowCut>=0 && s.flowCut<1 && s.flowAmount>=0 && s.flowAmount<=2) ||
       s.atlas<0 || s.atlas>3 || (s.atlas && !s.models) || s.atlasStride<1 || s.atlasStride>8 ||
       !(s.atlasScale>=4 && s.atlasScale<=64 && s.atlasGate>=0 && s.atlasGate<=1 && s.atlasAmount>=0 && s.atlasAmount<=2 && s.atlasPrior>=0 && s.atlasPrior<=10) ||
       !(s.histogram>=0 && s.histogram<=4 && s.colorPrior>0 && s.colorPrior<=50 && s.colorGate>=0 && s.colorGate<=1) ||
       !(s.envelope>=0 && s.envelope<=10 && s.clearance>=0 && s.clearance<=50) ||
       (s.clearance>0 && !(s.envelope>0)) ||
       s.band<0 || s.band>3 || (s.band && (!s.models || s.modelLevel==0 || s.support)) || (s.bandScalar && !s.band) ||
       s.bandViews<2 || s.bandViews>8 || (s.band && s.bandViews>s.tieViews) ||
       s.bandMin<2 || s.bandMin>32 || s.bandPolicy<0 || s.bandPolicy>3 ||
       !(s.bandPeak>=0 && s.bandPeak<=2 && s.bandOffset>0 && s.bandOffset<=64 && s.bandMargin>=0 && s.bandMargin<=2 && s.bandFloor>=-1 && s.bandFloor<=1) ||
       s.surfaceEvidence<0 || s.surfaceEvidence>3 || (s.surfaceEvidence && !s.models) ||
       s.surfaceCandidates<2 || s.surfaceCandidates>4 || !(s.surfaceWeight>0 && s.surfaceWeight<=5) ||
       ((s.histogram>0 || s.envelope>0) && !s.models) ||
       !(s.appearance>=0 && s.appearance<=5.f) || s.models<0 || s.models>64 || s.modelLevel<0 || (s.models && s.modelLevel>s.start) ||
       s.tieViews<1 || s.tieViews>8 || s.poolSize<256 || s.poolSize>1048576 ||
       s.proposals<1 || s.proposals>32768 || s.tests<4 || s.tests>s.poolSize ||
       s.consensus<0 || s.consensus>20 || !(s.distance>0 && s.gate>0 && s.modelCost>0) ||
       !(s.context>=0.f && s.context<=1.f && s.contrast>0.f) || s.contextStep<1 || s.contextStep>3 ||
       s.lean>6 || (s.lean>=0 && (s.fineViews>3 || s.fineSearch>1)) || s.children<1 || s.children>4 || s.threads<1 || s.threads>128 ||
       !(s.visibility>=0 && s.visibility<=5.f && (s.visibility==0 || s.visibility>=.03f)) ||
       !(s.geometry>=0.f && s.confidence>=0.f && s.tilt>=0.f && s.prior>=0.f))
        throw std::runtime_error("unsupported settings");
    return s;
}
__global__ void validateFields(Geometry g,Field f,unsigned* count) {
    Ray r=threadRay(g);
    if(!g.in(r.x,r.y))return;
    int i=r.id();
    auto p=f.plane[i];
    int label=(!r.lens().inside(p.x)||!isfinite(p.y)||!isfinite(p.z)||!isfinite(p.w)||
              (f.views[i]>>r.lens().count))?0:(f.quality[i]>=128?1:f.quality[i]>0?2:3);
    for(int k=0;k<4;k++){
        unsigned active=__activemask();
        unsigned matches=__ballot_sync(active,label==k);
        if(matches && (__ffs(matches)-1)==threadIdx.x)atomicAdd(count+k,__popc(matches));
    }
}
void diagnostics(Geometry g,FieldData& field,Settings s,const std::string& dump) {
    if(s.verify){
        Buffer<unsigned> count(4);
        count.fill();
        validateFields<<<g.blocks(),dim3(32,4)>>>(g,field.get(),count.get());
        unsigned v[4];
        count.read(v);
        std::cout<<"check "<<g.step<<" bad "<<v[0]<<" strong "<<v[1]<<" fitted "<<v[2]<<" other "<<v[3]<<std::endl;
        if(v[0]||v[1]+v[2]+v[3]!=unsigned(g.size()))throw std::runtime_error("failed field checks");
    }
    if(!dump.empty()){
        fs::create_directories(dump);
        auto copy=[&](const void* p,size_t n,std::string type){
            std::ofstream f(fs::path(dump)/(std::to_string(g.step)+"."+type),std::ios::binary);
            f.exceptions(std::ios::badbit|std::ios::failbit);
            std::vector<char> data(1<<24);
            auto begin=static_cast<const char*>(p);
            while(n){
                size_t size=std::min(n,data.size());
                CUDA(cudaMemcpy(data.data(),begin,size,cudaMemcpyDeviceToHost));
                f.write(data.data(),size);begin+=size;n-=size;
            }
            f.close();
        };
        copy(field.plane.get(),field.plane.size()*sizeof(float4),"planes");
        copy(field.mask.get(),field.mask.size()*sizeof(unsigned),"masks");
        copy(field.q.get(),field.q.size(),"quality");
    }
}
void searchLevel(Geometry g,Geometry parent,FieldData& current,FieldData& next,
                 const std::vector<View>& scene,pictures::Pictures& images,Settings s,Runtime& time,
                 const float4* alternate=nullptr){
    int d=g.step;
    next=FieldData(g.size());
    Choices choices(g,s.sources);
    if(d==s.start && s.core.passes){
        bootstrap(scene,images,g.image,g.w,g.h,g.step,s.core,s.threads,s.seed,next.plane.get(),next.mask.get(),next.q.get());
        time.mark("bootstrap",d);
    }else if(d==s.start && s.sweep){
        sweep(g,choices.update(g,{},-1),next.get(),s,time);
    }else if(d==s.start){
        initialize(g,choices.update(g,{},-1),next.get(),s);
        time.mark("initial",d);
    }else{
        if(alternate){
            if(d!=1 || !sampling.delayed())throw std::runtime_error("invalid alternate lifetime");
            mixture::promoteHalf(g,parent,current.get(),next.get(),s,{alternate,sampling});
        }else subdivide(g,parent,current.get(),next.get(),s);
        time.mark("subdivide",d);
    }
    current=std::move(next);
    next=FieldData();
    if(s.contrastBins && d==s.contrastLevel)
        proposeContrast(g,choices.update(g,current.get(),0),current.get(),s,time);
    if(s.levels[d] || d>=s.weakLevel)next=FieldData(g.size());
    for(int i=0;i<s.levels[d];i++){
        Tiles t=choices.update(g,current.get(),i);
        if(d==1 && refresh::schedule.spacing){
            refresh::revisit(g,t,current.get(),next.get(),s,i,d<s.start || i>=2,refresh::schedule,time);
            continue;
        }
        propagate(g,t,current.get(),next.get(),s,i,d<s.start || i>=2);
        std::swap(current,next);
        time.mark("propagate",d);
    }
    if(d>=s.weakLevel){
        Tiles t=choices.update(g,current.get(),0);
        classify(g,t,current.get(),next.get(),s);
        std::swap(current,next);
        time.mark("classify",d);
        if(s.orientationTable)gatherNormals(g,t,current.get(),s,time);
        for(int i=0;i<s.weakRounds;i++){
            bool extended=s.anchor && d>=s.anchorLevel;
            if(extended){
                anchorSearch(g,t,current.get(),next.get(),s,i);
#ifdef IDPE_ANCHOR_OBSERVER
                observeAnchors(g,t,current.get(),next.get(),s,i,observationDirectory);
#endif
            }
            else weak(g,t,current.get(),next.get(),s,i);
            std::swap(current,next);
            time.mark(extended?"anchors":"weak",d);
        }
    }
}
// Run a separate sequence of random proposals. The alternate sequence may
// cover a wider physical support and use its own initial disparity sweep.
Settings alternate(Settings alt){
    alt.seed^=0xc02d17d5u;
    alt.core.passes=alt.core.first=0;
    alt.sweep=alt.rivalSweep;
    if(alt.rival>=2){
        alt.patch=alt.patch==6?5:6;
        alt.visibility=alt.visibility>.1f?.07f:.21f;
        alt.geometry=alt.geometry>.1f?.04f:.18f;
        alt.orient=alt.orient?0:1;
        alt.samples=std::max(24,alt.samples);
    }
    return alt;
}
#include "tree.inc"
#include "knots.inc"
int solve(int argc,char** argv){
    if(argc<2)throw std::runtime_error("usage: adaptive <DPE input> [--levels 0,0,1,3,5] [--profile]");
    Runtime time;
    std::string dump;
    resolve::Config comparison;
    height::Plan regions;
    auto s=parse(argc,argv,dump,comparison,regions);time.profile=s.profile;
    comparison.validate(s);
    sampling.validate(s,comparison.mode,regions.mode);
    {
        auto p=refresh::schedule;
        if(p.spacing<0 || p.spacing>16 || (!p.spacing && (p.dense || !p.broadcast)) ||
           (p.spacing && (s.start<2 || s.levels[1]<1 || s.knots || s.rival)))
            throw std::runtime_error("refresh requires a regular half-resolution propagation level");
    }
    if(regions.mode<0 || regions.mode>4 || regions.bins<1 || regions.bins>16384 ||
       regions.step<1 || regions.step>32 || !(regions.tolerance>=0 && regions.tolerance<=.1f) ||
       (regions.mode && (!s.models || !s.gauge || s.atlas || s.support || s.jet || s.band || comparison.mode ||
       ((regions.mode&2) && !s.hold))))throw std::runtime_error("invalid region height settings");
#ifdef IDPE_ANCHOR_OBSERVER
    observationDirectory=dump;
    if(dump.empty() || !s.anchor || !s.ordered || s.start>4 || s.calibrate)
        throw std::runtime_error("diagnostic requires a dumped ordered anchor solve with fixed cameras");
#endif
    fs::path root=argv[1];
    if(fs::exists(root/"DPE/DPE.ply"))throw std::runtime_error("output already exists");
    auto scene=loadViews(root);

    std::vector<std::string> files;
    for(auto& v:scene)files.push_back(v.jpeg);
    auto images=pictures::read(files,s.threads);
    if(std::int64_t(images.w)*images.h*images.n>INT_MAX)throw std::runtime_error("too many samples for 32-bit indexing");
    for(auto& v:scene){v.cam.width=images.w;v.cam.height=images.h;}
    std::vector<View> outputViews;
    if(s.gauge){
        outputViews=scene;
        std::vector<gauge::Pose> poses;
        for(const auto& v:scene)
            poses.push_back(gauge::Pose::read((root/"cams"/(key(v.id)+"_cam.txt")).string()));
        gauge::Frame frame(poses);
        for(size_t i=0;i<scene.size();i++)frame.transform(poses[i]).copy(scene[i].cam);
        s.unit=frame.scale;
    }
    if(s.motionPrior>0)s.motion=trajectory::from(scene,s.motionRidge,s.motionExponent);
    if(s.orient>=2)s.up=horizon::Basis::from(scene).up;
    std::cout<<"AdaptiveDPE "<<scene.size()<<" views, "<<images.w<<" x "<<images.h<<" scales "<<s.start+1<<" seed "<<s.seed<<std::endl;
    time.mark("input");
    fs::create_directories(root/"DPE");
    auto path=(root/"DPE/DPE.ply").string();
    cloud::Preparation output(path,size_t(images.w)*images.h*images.n,s.writer,s.threads);
    int above=s.context>0?s.contextStep:0;
    bool charts=s.peaks>=5 || s.challenge;
    auto retained=[&](int d){return (s.review && d==4) || (s.surfaceEvidence>1 && (d==2 || d==4)) || (charts && (d==2 || d==s.peakWide));};
    auto top=std::max({s.start+above,(s.review || s.surfaceEvidence>1)?4:0,charts?s.peakWide:0});
    auto pyramid=buildLevels(scene,images,top,s.floatImages);
    if(s.surfaceEvidence>1)for(int i=0;i<3;i++)s.surfaceLevels[i]=pyramid[2*i]->g.image;
    time.mark("pyramid");
    FieldData current,rival;
    Buffer<float4> alternateField;
    Buffer<float4> directions;
    if(s.normalPrior>0 || s.normalModels>0 || s.modeSeeds){
        directions.reset(2*axial::count);directions.fill();
        s.orientationTable=directions.get();
    }
    for(int d=s.start;d>=0;d--){
        Geometry g=pyramid[d]->g;
        if(above)s.overview=pyramid[d+above]->g.image;
        std::cout<<"scale "<<d<<" "<<g.w<<"x"<<g.h<<" rounds "<<s.levels[d]<<std::endl;
        s.seed+=9973u;
        Geometry parent=d<s.start?pyramid[d+1]->g:Geometry{};
        FieldData next;
        if(s.rival && d>=s.rivalLevel){
            FieldData work;
            searchLevel(g,parent,rival,work,scene,images,alternate(s),time);
            if(s.verify)diagnostics(g,rival,s,"");
        }
        searchLevel(g,parent,current,next,scene,images,s,time,alternateField.get());
        if(alternateField.size())alternateField.reset(0);
        if(d<s.start && !above && !retained(d+1))pyramid[d+1].reset();
        if(s.rival && d==s.rivalLevel){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.tieViews);
            auto t=extra.update(g,{},-1);
            compareSearches(g,pyramid[d-1]->g,t,current.get(),rival.get(),next.get(),s);
            std::swap(current,next);
            rival=FieldData();
            time.mark("rival",d);
        }
        if(s.transfer && d==s.transferLevel){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.tieViews);
            for(int j=0;j<s.transferRounds;j++) {
                auto t=extra.update(g,current.get(),j);
                forwardTransfer(g,t,current.get(),next.get(),images,s,time);
                std::swap(current,next);
            }
        }
        if(s.calibrate && s.calibrate<4 && d==s.calibrateLevel)calibrate(pyramid,scene,g,current.get(),s,time);
        if(s.tensor && d==s.tensorLevel){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.tensorViews);
            for(int it=0;it<s.tensorRounds;it++){
                auto tiles=extra.update(g,current.get(),it);
                tensorScan(g,tiles,current.get(),next.get(),s,it);
                std::swap(current,next);
            }
            time.mark("tensor",d);
        }
        if(s.sharedMode && d==s.sharedLevel){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.sharedViews);
            for(int it=0;it<s.sharedRounds;it++){
                auto tiles=extra.update(g,current.get(),it);
                sharedScan(g,tiles,current.get(),next.get(),s,it);
                std::swap(current,next);
            }
            time.mark("shared",d);
        }
        if(s.curveMode && (d==s.curveLevel || (s.curveMode==4 && d>s.curveLevel))){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.tieViews);
            refineCurve(g,extra.update(g,current.get(),0),current.get(),next.get(),s,time);
            std::swap(current,next);
        }
        if(s.polish && (d==s.polishLevel || (s.polish==3 && d>s.polishLevel))){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,std::max(s.polishViews,s.sources));
            auto t=extra.update(g,current.get(),0);
            for(int i=0;i<s.polishSteps;i++) {
                polish(g,t,current.get(),next.get(),s);
                std::swap(current,next);
            }
            time.mark("polish",d);
        }
        if(s.relaxMode && (d==s.relaxLevel || (s.relaxMode==4 && d==s.relaxLevel+1))){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.tieViews);
            relax(g,extra.update(g,current.get(),0),current.get(),next.get(),images,s,time);
            std::swap(current,next);
        }
        if(s.local && d==s.localLevel){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.tieViews);
            localFit(g,extra.update(g,current.get(),0),current.get(),next.get(),s,time);
            std::swap(current,next);
        }
        if(s.review && d==2){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.reviewViews);
            review(pyramid[0]->g,g,pyramid[4]->g,extra.update(g,current.get(),0),current.get(),next.get(),s);
            std::swap(current,next);
            time.mark("review",d);
        }
        if(s.tileMode && d==s.tileLevel){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.tieViews);
            regionFit(g,extra.update(g,current.get(),0),current.get(),next.get(),images,s,time);
            std::swap(current,next);
        }
        FieldData before;
        if((s.witness || s.challenge) && ((s.support && d==s.supportLevel) || (s.models && d==s.modelLevel))){
            before=FieldData(g.size());
            CUDA(cudaMemcpyAsync(before.plane.get(),current.plane.get(),sizeof(float4)*g.size(),cudaMemcpyDeviceToDevice));
            CUDA(cudaMemcpyAsync(before.mask.get(),current.mask.get(),sizeof(unsigned)*g.size(),cudaMemcpyDeviceToDevice));
            CUDA(cudaMemcpyAsync(before.q.get(),current.q.get(),g.size(),cudaMemcpyDeviceToDevice));
            time.mark("save_ties",d);
        }
        if(s.support && d==s.supportLevel){
            if(!next.plane.size())next=FieldData(g.size());
            Choices extra(g,s.tieViews);
            auto t=extra.update(g,current.get(),0);
            if(support(scene,g,pyramid[0]->g,t,current.get(),next.get(),images,s,time))std::swap(current,next);
        }
        if(s.models && d==s.modelLevel){
            if(!next.plane.size())next=FieldData(g.size());
            Choices support(g,s.tieViews);
            auto ties=support.update(g,current.get(),0);
            expand(g,pyramid[0]->g,ties,current.get(),next.get(),images,s,time,dump,regions);
            if(comparison.mode)resolve::choose(g,current.get(),next.get(),comparison,scene,pyramid,s.unit,time);
            if(sampling.delayed())alternateField=std::move(current.plane);
            else if(sampling.rule){
                mixture::assign<<<g.blocks(),dim3(32,4)>>>(g,current.get(),next.get(),sampling);
                time.mark("mixture",d);
            }
            std::swap(current,next);
        }
        if(before.plane.size() && s.witness){
            Choices extra(g,s.tieViews);
            verifyModels(g,extra.update(g,before.get(),0),before.get(),current.get(),s,time);
        }
        if(before.plane.size() && s.challenge)challengeModels(g,before.get(),current.get(),s,time,pyramid);
        if(above && !retained(d+above))pyramid[d+above].reset();
        if(s.peaks && d==0)refinePeaks(g,current.get(),s,time,pyramid);
        // Late modes keep the supplied cameras for every photo sweep.
        if(s.calibrate>=4 && d==0)calibrate(pyramid,scene,g,current.get(),s,time);
        diagnostics(g,current,s,dump);
        if(s.verify || !dump.empty())time.mark("checks",d);
        if(s.knots && d==s.knots){
            knots::native(pyramid,current,next,s,time);
            diagnostics(pyramid[0]->g,current,s,dump);
            break;
        }
    }
    finalCloud(s.gauge?outputViews:scene,pyramid[0]->g,current,images,path,s,time,output);
    CUDA(cudaDeviceSynchronize());
    std::cout<<"internal_seconds "<<time.total()<<std::endl;
    return 0;
}
}
}
int main(int argc,char** argv){
    try{return idpe::adaptive::solve(argc,argv);}
    catch(std::exception& e){std::cerr<<"AdaptiveDPE error: "<<e.what()<<std::endl;return 1;}
}
