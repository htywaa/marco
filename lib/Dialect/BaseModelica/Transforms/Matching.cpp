#define DEBUG_TYPE "matching"

#include "marco/Dialect/BaseModelica/Transforms/Matching.h"
#include "marco/Dialect/BaseModelica/Analysis/VariableAccessAnalysis.h"
#include "marco/Dialect/BaseModelica/IR/BaseModelica.h"
#include "marco/Dialect/BaseModelica/Transforms/Modeling/Bridge.h"
#include "marco/Modeling/Matching.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"
#include "mlir/IR/IRMapping.h"

namespace mlir::bmodelica {
#define GEN_PASS_DEF_MATCHINGPASS
#include "marco/Dialect/BaseModelica/Transforms/Passes.h.inc"
} // namespace mlir::bmodelica

using namespace ::mlir::bmodelica;
using namespace ::mlir::bmodelica::bridge;

using MatchingGraph =
    ::marco::modeling::MatchingGraph<VariableBridge *, EquationBridge *>;

namespace {
/// Utility class to pack the matching graph with its underlying storage.
class MatchingGraphWrapper {
  MatchingGraph graph;
  std::shared_ptr<Storage> storage;

public:
  MatchingGraphWrapper(MatchingGraph graph, std::shared_ptr<Storage> storage)
      : graph(std::move(graph)), storage(std::move(storage)) {}

  MatchingGraph &operator*() { return graph; }

  const MatchingGraph &operator*() const { return graph; }

  MatchingGraph *operator->() { return &graph; }

  const MatchingGraph *operator->() const { return &graph; }

  Storage &getStorage() {
    assert(storage && "Storage not set");
    return *storage;
  }

  const Storage &getStorage() const {
    assert(storage && "Storage not set");
    return *storage;
  }
};
} // namespace

namespace {
class MatchingPass
    : public mlir::bmodelica::impl::MatchingPassBase<MatchingPass>,
      public VariableAccessAnalysis::AnalysisProvider {
public:
  using MatchingPassBase::MatchingPassBase;

  void runOnOperation() override;

  std::optional<std::reference_wrapper<VariableAccessAnalysis>>
  getCachedVariableAccessAnalysis(EquationTemplateOp op) override;

private:
  mlir::LogicalResult processModelOp(ModelOp modelOp);

  std::optional<std::reference_wrapper<VariableAccessAnalysis>>
  getVariableAccessAnalysis(EquationTemplateOp equationTemplate,
                            mlir::SymbolTableCollection &symbolTableCollection);

  mlir::LogicalResult
  match(mlir::IRRewriter &rewriter, ModelOp modelOp,
        llvm::SmallVectorImpl<EquationInstanceOp> &equations, // [修改]
        mlir::SymbolTableCollection &symbolTable,
        llvm::function_ref<std::optional<IndexSet>(VariableOp)>
            matchableIndicesFn,
        bool isInitial = false,
        llvm::DenseSet<mlir::Attribute> *promotedStarts = nullptr); // [新增参数]

  std::optional<MatchingGraphWrapper>
  buildMatchingGraph(mlir::SymbolTableCollection &symbolTableCollection,
                     llvm::ArrayRef<VariableOp> variableOps,
                     llvm::ArrayRef<EquationInstanceOp> equationOps,
                     llvm::function_ref<std::optional<IndexSet>(VariableOp)>
                         matchableIndicesFn);
};
} // namespace

namespace {
  // [新增]：承载生成的算子，方便回退时擦除
  struct PromotedEquation {
    EquationInstanceOp instance;
    EquationTemplateOp templateOp;
    InitialOp initialOp;
  };
  
  // [修改返回值]：从 EquationInstanceOp 改为 PromotedEquation
  static PromotedEquation promoteStartToEquation(
      mlir::IRRewriter &rewriter, StartOp startOp, ModelOp modelOp,
      mlir::SymbolTableCollection &symbolTableCollection) {
    
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    mlir::Location loc = startOp.getLoc();
  
    // 1. 将后续的新方程模板插入到 startOp 之后
    rewriter.setInsertionPointAfter(startOp);
  
    auto variable = symbolTableCollection.lookupSymbolIn<VariableOp>(
        modelOp, startOp.getVariableAttr());
  
    VariableType variableType = variable.getVariableType();
    int64_t expressionRank = 0;
  
    auto yieldOp =
        mlir::cast<YieldOp>(startOp.getBodyRegion().back().getTerminator());
    mlir::Value expressionValue = yieldOp.getValues()[0];
  
    if (auto expressionShapedType =
            mlir::dyn_cast<mlir::ShapedType>(expressionValue.getType())) {
      expressionRank = expressionShapedType.getRank();
    }
  
    int64_t variableRank = variableType.getRank();
    assert(variableRank >= expressionRank);
  
    // 2. 创建 EquationTemplateOp
    auto templateOp = rewriter.create<EquationTemplateOp>(loc);
    mlir::Block *templateBody = templateOp.createBody(variableRank);
    rewriter.setInsertionPointToStart(templateBody);
  
    auto inductions = templateOp.getInductionVariables();
    assert(startOp.getVariable().getNestedReferences().empty());
  
    mlir::Value lhs = rewriter.create<VariableGetOp>(
        loc, variableType.unwrap(), startOp.getVariable().getRootReference());
  
    if (!inductions.empty()) {
      lhs = rewriter.create<TensorExtractOp>(loc, lhs, inductions);
    }
  
    // 3. 克隆 StartOp 中的计算逻辑（抛弃 YieldOp）
    mlir::IRMapping mapping;
    for (auto &op : startOp.getOps()) {
      if (!mlir::isa<YieldOp>(op)) {
        rewriter.clone(op, mapping);
      }
    }
  
    mlir::Value rhs = mapping.lookup(expressionValue);
    rewriter.setInsertionPointToEnd(templateBody);
  
    if (expressionRank != 0) {
      rhs = rewriter.create<TensorExtractOp>(
          rhs.getLoc(), rhs, inductions.take_back(expressionRank));
    }
  
    // 4. 构建方程左右两边的等式约束
    mlir::Value lhsTuple = rewriter.create<EquationSideOp>(loc, lhs);
    mlir::Value rhsTuple = rewriter.create<EquationSideOp>(loc, rhs);
    rewriter.create<EquationSidesOp>(loc, lhsTuple, rhsTuple);
  
    // 5. 实例化 EquationInstanceOp 并包裹在 InitialOp 中
    rewriter.setInsertionPointAfter(templateOp);
    auto initialOp = rewriter.create<InitialOp>(loc);
    rewriter.createBlock(&initialOp.getBodyRegion());
    rewriter.setInsertionPointToStart(initialOp.getBody());
  
    auto instanceOp = rewriter.create<EquationInstanceOp>(loc, templateOp);
    instanceOp.getProperties().setIndices(variable.getIndices());
  
    // [修改]：返回三个关键的 Op
    return {instanceOp, templateOp, initialOp};
  }
  } // namespace

void MatchingPass::runOnOperation() {
  llvm::SmallVector<ModelOp, 1> modelOps;

  walkClasses(getOperation(), [&](mlir::Operation *op) {
    if (auto modelOp = mlir::dyn_cast<ModelOp>(op)) {
      modelOps.push_back(modelOp);
    }
  });

  auto runFn = [&](mlir::Operation *op) {
    auto modelOp = mlir::cast<ModelOp>(op);
    LLVM_DEBUG(llvm::dbgs() << "Input model:\n" << modelOp << "\n");

    if (mlir::failed(processModelOp(modelOp))) {
      return mlir::failure();
    }

    LLVM_DEBUG(llvm::dbgs() << "Output model:\n" << modelOp << "\n");
    return mlir::success();
  };

  if (mlir::failed(
          mlir::failableParallelForEach(&getContext(), modelOps, runFn))) {
    return signalPassFailure();
  }

  // Determine the analyses to be preserved.
  markAnalysesPreserved<DerivativesMap>();
}

std::optional<std::reference_wrapper<VariableAccessAnalysis>>
MatchingPass::getCachedVariableAccessAnalysis(EquationTemplateOp op) {
  mlir::ModuleOp moduleOp = getOperation();
  mlir::Operation *parentOp = op->getParentOp();
  llvm::SmallVector<mlir::Operation *> parentOps;

  while (parentOp != moduleOp) {
    parentOps.push_back(parentOp);
    parentOp = parentOp->getParentOp();
  }

  mlir::AnalysisManager analysisManager = getAnalysisManager();

  for (mlir::Operation *currentParentOp : llvm::reverse(parentOps)) {
    analysisManager = analysisManager.nest(currentParentOp);
  }

  return analysisManager.getCachedChildAnalysis<VariableAccessAnalysis>(op);
}

mlir::LogicalResult MatchingPass::processModelOp(ModelOp modelOp) {
  VariableAccessAnalysis::IRListener variableAccessListener(*this);
  mlir::IRRewriter rewriter(&getContext(), &variableAccessListener);

  // Collect the equations.
  llvm::SmallVector<EquationInstanceOp> initialEquations;
  llvm::SmallVector<EquationInstanceOp> mainEquations;
  modelOp.collectInitialEquations(initialEquations);
  modelOp.collectMainEquations(mainEquations);

  // The symbol table collection to be used for caching.
  mlir::SymbolTableCollection symbolTableCollection;

  // Get the derivatives map.
  const DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;

  // Perform the matching on the 'initial conditions' model.
  if (!initialEquations.empty()) {
    auto matchableIndicesFn =
        [&](VariableOp variable) -> std::optional<IndexSet> {
      return variable.getIndices();
    };

    if (mlir::failed(match(rewriter, modelOp, initialEquations,
                           symbolTableCollection, matchableIndicesFn, true))) { // [传入 true]
      modelOp.emitError()
          << "Matching failed for the 'initial conditions' model";
      return mlir::failure();
    }
  }

  // Perform the matching on the 'main' model.
  if (!mainEquations.empty()) {
    auto matchableIndicesFn =
        [&](VariableOp variable) -> std::optional<IndexSet> {
      if (variable.isReadOnly()) {
        // Read-only variables are handled by initial equations.
        return std::nullopt;
      }

      IndexSet variableIndices = variable.getIndices();

      mlir::SymbolRefAttr variableName =
          mlir::SymbolRefAttr::get(variable.getSymNameAttr());

      if (auto derivedIndices =
              derivativesMap.getDerivedIndices(variableName)) {
        if (variable.getVariableType().isScalar()) {
          return std::nullopt;
        }

        IndexSet result = variableIndices - derivedIndices->get();

        if (result.empty()) {
          return std::nullopt;
        }

        return result;
      }

      return variableIndices;
    };

    if (mlir::failed(match(rewriter, modelOp, mainEquations,
                           symbolTableCollection, matchableIndicesFn, false))) { // [传入 false]
      modelOp.emitError() << "Matching failed for the 'main' model";
      return mlir::failure();
    }
  }

  return mlir::success();
}

std::optional<std::reference_wrapper<VariableAccessAnalysis>>
MatchingPass::getVariableAccessAnalysis(
    EquationTemplateOp equationTemplate,
    mlir::SymbolTableCollection &symbolTableCollection) {
  mlir::ModuleOp moduleOp = getOperation();
  mlir::Operation *parentOp = equationTemplate->getParentOp();
  llvm::SmallVector<mlir::Operation *> parentOps;

  while (parentOp != moduleOp) {
    parentOps.push_back(parentOp);
    parentOp = parentOp->getParentOp();
  }

  mlir::AnalysisManager analysisManager = getAnalysisManager();

  for (mlir::Operation *op : llvm::reverse(parentOps)) {
    analysisManager = analysisManager.nest(op);
  }

  if (auto analysis =
          analysisManager.getCachedChildAnalysis<VariableAccessAnalysis>(
              equationTemplate)) {
    return *analysis;
  }

  auto &analysis = analysisManager.getChildAnalysis<VariableAccessAnalysis>(
      equationTemplate);

  if (mlir::failed(analysis.initialize(symbolTableCollection))) {
    return std::nullopt;
  }

  return std::reference_wrapper(analysis);
}

namespace {
void printMatchingGraph(const MatchingGraph &graph) {
  for (auto vertexDescriptor :
       llvm::make_range(graph.variablesBegin(), graph.variablesEnd())) {
    auto variable = graph.getVariable(vertexDescriptor);
    llvm::errs() << "Variable " << variable.getProperty()->getId() << "\n";
    llvm::errs() << "  - Indices: " << variable.getIndices() << "\n";
    llvm::errs() << "  - Matched indices: " << variable.getMatched() << "\n";
  }

  for (auto vertexDescriptor :
       llvm::make_range(graph.equationsBegin(), graph.equationsEnd())) {
    const auto &equation = graph.getEquation(vertexDescriptor);
    llvm::errs() << "Equation ";
    equation.getProperty()->getOp().printInline(llvm::errs());
    llvm::errs() << "\n";
    llvm::errs() << "  - Indices: " << equation.getIndices() << "\n";
    llvm::errs() << "  - Matched indices: " << equation.getMatched() << "\n";
  }
}
} // namespace

mlir::LogicalResult
MatchingPass::match(mlir::IRRewriter &rewriter, ModelOp modelOp,
                    llvm::SmallVectorImpl<EquationInstanceOp> &equations, // [修改]
                    mlir::SymbolTableCollection &symbolTableCollection,
                    llvm::function_ref<std::optional<IndexSet>(VariableOp)>
                        matchableIndicesFn,
                    bool isInitial,
                    llvm::DenseSet<mlir::Attribute> *promotedStarts) { // [新增参数]
  llvm::SmallVector<VariableOp> variables;
  modelOp.collectVariables(variables);

  auto optionalMatchingGraph = buildMatchingGraph(
      symbolTableCollection, variables, equations, matchableIndicesFn);

  if (!optionalMatchingGraph) {
    return mlir::failure();
  }

  auto &matchingGraph = *optionalMatchingGraph;

  auto numberOfScalarEquations = matchingGraph->getNumberOfScalarEquations();
  auto numberOfScalarVariables = matchingGraph->getNumberOfScalarVariables();

  // [修改]：如果是初始化阶段，欠定不报错，放行让其进入匹配和Fallback环节
  if (numberOfScalarEquations < numberOfScalarVariables && !isInitial) {
    modelOp.emitError() << "Underdetermined model. Found "
                        << numberOfScalarEquations << " scalar equations and "
                        << numberOfScalarVariables << " scalar variables.";

    return mlir::failure();
  }

  if (numberOfScalarEquations > numberOfScalarVariables) {
    // [终极高指标 DAE 降维 Fallback]
    if (!isInitial) {
      llvm::DenseSet<mlir::Operation*> eraseSet;
      
      for (auto eqVertex : llvm::make_range(matchingGraph->equationsBegin(), matchingGraph->equationsEnd())) {
        // [修复1]：使用 Public API: getEdgesBegin 和 getEdgesEnd
        auto edgesBegin = matchingGraph->getEdgesBegin(eqVertex);
        auto edgesEnd = matchingGraph->getEdgesEnd(eqVertex);
        
        // 如果没有关联变量（没有边），说明它是已被积分器隐式取代的冗余约束
        if (edgesBegin == edgesEnd) {
          auto baseId = matchingGraph->getEquation(eqVertex).getId().getBaseId();
          auto &eqBridge = matchingGraph.getStorage().getEquation(baseId);
          eraseSet.insert(eqBridge.getOp());
        }
      }

      if (!eraseSet.empty()) {
        LLVM_DEBUG(llvm::dbgs() << "Dropping " << eraseSet.size() 
                                << " redundant constraint equation(s) to fix overdetermination.\n");
        llvm::SmallVector<EquationInstanceOp> filteredEquations;
        
        for (auto eq : equations) {
          if (eraseSet.contains(eq)) {
            rewriter.eraseOp(eq);
          } else {
            filteredEquations.push_back(eq);
          }
        }
        
        // 带着净化后的方程组，重新构建图并进行递归匹配！
        return match(rewriter, modelOp, filteredEquations, symbolTableCollection, matchableIndicesFn, isInitial, promotedStarts);
      }
    }

    modelOp.emitError() << "Overdetermined model. Found "
                        << numberOfScalarEquations << " scalar equations and "
                        << numberOfScalarVariables << " scalar variables.";

    return mlir::failure();
  }

  // Apply the matching algorithm.
  MatchingGraph::MatchingOptions matchingOptions;
  matchingOptions.enableLeafNodesSimplification = enableSimplificationAlgorithm;
  matchingOptions.enableScalarization = enableScalarization;
  matchingOptions.scalarAccessThreshold = scalarAccessThreshold;

  using MatchingSolution = MatchingGraph::MatchingSolution;
  llvm::SmallVector<MatchingSolution> matchingSolutions;
  llvm::SmallVector<MatchingGraph::Variable::Id> unmatchedVars;

  llvm::DenseSet<mlir::Attribute> localPromotedStarts;
  if (promotedStarts == nullptr) {
    promotedStarts = &localPromotedStarts;
  }

  if (!matchingGraph->match(matchingSolutions, unmatchedVars, matchingOptions)) {

    if (isInitial && numberOfScalarEquations < numberOfScalarVariables) {
      LLVM_DEBUG(llvm::dbgs() << "Attempting Oracle-based Strict Priority Fallback...\n");
      const DerivativesMap &derivativesMap = modelOp.getProperties().derivativesMap;

      std::vector<StartOp> pass1, pass2, pass3;
      for (StartOp startOp : modelOp.getOps<StartOp>()) {
        mlir::SymbolRefAttr varName = startOp.getVariableAttr();
        if (promotedStarts->contains(varName) || startOp.getFixed()) continue;

        bool isExplicit = !startOp.getImplicit();
        bool isState = derivativesMap.getDerivedIndices(varName) != std::nullopt;

        if (isExplicit && isState) pass1.push_back(startOp);
        else if (isExplicit && !isState) pass2.push_back(startOp);
        else if (!isExplicit && isState) pass3.push_back(startOp);
      }

      std::vector<StartOp> prioritizedStarts;
      prioritizedStarts.insert(prioritizedStarts.end(), pass1.begin(), pass1.end());
      prioritizedStarts.insert(prioritizedStarts.end(), pass2.begin(), pass2.end());
      prioritizedStarts.insert(prioritizedStarts.end(), pass3.begin(), pass3.end());

      size_t originalUnmatchedCount = unmatchedVars.size();
      bool promotedAny = false;

      for (StartOp candidate : prioritizedStarts) {
        mlir::SymbolRefAttr varName = candidate.getVariableAttr();
        LLVM_DEBUG(llvm::dbgs() << "Probing start value of " << varName << "...\n");

        PromotedEquation promoted = promoteStartToEquation(rewriter, candidate, modelOp, symbolTableCollection);
        equations.push_back(promoted.instance);

        auto tempGraphWrapper = buildMatchingGraph(symbolTableCollection, variables, equations, matchableIndicesFn);
        if (tempGraphWrapper) {
          llvm::SmallVector<MatchingSolution> testSolutions;
          llvm::SmallVector<MatchingGraph::Variable::Id> testUnmatched;
          
          // 强制匹配并获取最新的悬空变量情况
          tempGraphWrapper.value()->match(testSolutions, testUnmatched, matchingOptions);
          
          if (testUnmatched.size() < originalUnmatchedCount) {
            LLVM_DEBUG(llvm::dbgs() << "Probe SUCCESS: " << varName << " is structurally independent.\n");
            promotedStarts->insert(varName);
            promotedAny = true;
            break;
          }
        }

        LLVM_DEBUG(llvm::dbgs() << "Probe FAILED: " << varName << " causes conflict. Reverting.\n");
        equations.pop_back();
        rewriter.eraseOp(promoted.initialOp);
        rewriter.eraseOp(promoted.templateOp);
      }

      if (promotedAny) {
        return match(rewriter, modelOp, equations, symbolTableCollection, matchableIndicesFn, isInitial, promotedStarts);
      }
    }

    modelOp.emitError()
        << "Matching algorithm could not solve the matching problem. System might be strictly underdetermined.";

    printMatchingGraph(*matchingGraph);
    return mlir::failure();
  }

  // Keep track of the old instances to be erased.
  llvm::DenseSet<EquationInstanceOp> toBeErased;

  for (const MatchingSolution &solution : matchingSolutions) {
    // Scalar equations and scalar variables are masked as array equations and
    // array variables, so there should always be some matched indices.
    assert(!solution.getEquationIndices().empty());
    assert(!solution.getVariableIndices().empty());

    EquationBridge &equationBridge =
        matchingGraph.getStorage().getEquation(solution.getEquation());

    VariableBridge &variableBridge =
        matchingGraph.getStorage().getVariable(solution.getVariable());

    size_t equationRank = equationBridge.getOp().getInductionVariables().size();

    size_t variableRank = variableBridge.getOriginalIndices().rank();

    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(equationBridge.getOp());

    auto matchedEquationOp = rewriter.create<EquationInstanceOp>(
        equationBridge.getOp().getLoc(), equationBridge.getOp().getTemplate());

    matchedEquationOp.getProperties() = equationBridge.getOp().getProperties();

    if (equationRank != 0) {
      if (mlir::failed(matchedEquationOp.setIndices(
              solution.getEquationIndices(), symbolTableCollection))) {
        return mlir::failure();
      }
    }

    IndexSet matchedVariableIndices = solution.getVariableIndices();

    if (variableRank == 0) {
      matchedEquationOp.getProperties().match =
          Variable(variableBridge.getName(), {});
    } else {
      matchedEquationOp.getProperties().match =
          Variable(variableBridge.getName(), solution.getVariableIndices());
    }

    // Mark the old instance as obsolete.
    toBeErased.insert(equationBridge.getOp());
  }

  // Erase the old equation instances.
  for (EquationInstanceOp equation : toBeErased) {
    rewriter.eraseOp(equation);
  }

  return mlir::success();
}

std::optional<MatchingGraphWrapper> MatchingPass::buildMatchingGraph(
    mlir::SymbolTableCollection &symbolTableCollection,
    llvm::ArrayRef<VariableOp> variableOps,
    llvm::ArrayRef<EquationInstanceOp> equationOps,
    llvm::function_ref<std::optional<IndexSet>(VariableOp)>
        matchableIndicesFn) {
  MatchingGraph graph(&getContext());
  auto storage = Storage::create();

  for (VariableOp variableOp : variableOps) {
    if (auto indices = matchableIndicesFn(variableOp)) {
      auto symbolRefAttr =
          mlir::SymbolRefAttr::get(variableOp.getSymNameAttr());

      auto &bridge = storage->addVariable(symbolRefAttr, std::move(*indices));
      graph.addVariable(&bridge);
    }
  }

  for (EquationInstanceOp equationOp : equationOps) {
    auto &bridge = storage->addEquation(
        static_cast<int64_t>(storage->getEquations().size()), equationOp,
        symbolTableCollection);

    if (auto accessAnalysis = getVariableAccessAnalysis(
            equationOp.getTemplate(), symbolTableCollection)) {
      bridge.setAccessAnalysis(*accessAnalysis);
    }

    graph.addEquation(&bridge);
  }

  return MatchingGraphWrapper(std::move(graph), std::move(storage));
}

namespace mlir::bmodelica {
std::unique_ptr<mlir::Pass> createMatchingPass() {
  return std::make_unique<MatchingPass>();
}

std::unique_ptr<mlir::Pass>
createMatchingPass(const MatchingPassOptions &options) {
  return std::make_unique<MatchingPass>(options);
}
} // namespace mlir::bmodelica
