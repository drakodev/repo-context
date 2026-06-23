package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

type GoListPackage struct {
	ImportPath  string
	Dir         string
	GoFiles     []string
	TestGoFiles []string
	Export      string
	Standard    bool
}

type Report struct {
	Repo     string          `json:"repo"`
	Symbol   string          `json:"symbol,omitempty"`
	Limit    int             `json:"limit"`
	Packages []PackageReport `json:"packages"`
	Metrics  Metrics         `json:"metrics"`
}

type Metrics struct {
	Packages          int `json:"packages"`
	TypedPackages     int `json:"typed_packages"`
	Definitions       int `json:"definitions"`
	References        int `json:"references"`
	Implementations   int `json:"implementations"`
	TypeCheckFailures int `json:"type_check_failures"`
}

type PackageReport struct {
	ImportPath      string           `json:"import_path"`
	Dir             string           `json:"dir"`
	Files           []string         `json:"files"`
	Typed           bool             `json:"typed"`
	Error           string           `json:"error,omitempty"`
	Definitions     []SymbolFact     `json:"definitions,omitempty"`
	References      []ReferenceFact  `json:"references,omitempty"`
	Implementations []ImplementsFact `json:"implementations,omitempty"`
}

type SymbolFact struct {
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	File      string `json:"file"`
	Line      int    `json:"line"`
	Signature string `json:"signature,omitempty"`
}

type ReferenceFact struct {
	Name   string `json:"name"`
	Kind   string `json:"kind"`
	File   string `json:"file"`
	Line   int    `json:"line"`
	Target string `json:"target"`
}

type ImplementsFact struct {
	Type      string `json:"type"`
	Interface string `json:"interface"`
	File      string `json:"file"`
	Line      int    `json:"line"`
	Pointer   bool   `json:"pointer"`
}

type Analyzer struct {
	repo     string
	symbol   string
	limit    int
	packages map[string]GoListPackage
	exports  map[string]string
	cache    map[string]*CheckedPackage
	checking map[string]bool
	fallback types.Importer
	methods  map[string][]string
}

type CheckedPackage struct {
	goPackage *GoListPackage
	fset      *token.FileSet
	files     []*ast.File
	info      *types.Info
	typed     *types.Package
	err       string
}

func main() {
	repo := flag.String("repo", "", "repository root")
	symbol := flag.String("symbol", "", "optional symbol substring filter")
	limit := flag.Int("limit", 200, "maximum facts per package per category")
	flag.Parse()
	if *repo == "" {
		fatalf("missing --repo")
	}
	root, err := filepath.Abs(*repo)
	if err != nil {
		fatalf("resolve repo: %v", err)
	}
	packages, exports, err := goList(root)
	if err != nil {
		fatalf("%v", err)
	}
	analyzer := NewAnalyzer(root, packages, exports, *symbol, *limit)
	report := Report{Repo: root, Symbol: *symbol, Limit: *limit}
	for _, pkg := range packages {
		pkgReport := analyzer.analyzePackage(pkg.ImportPath)
		report.Metrics.Packages++
		if pkgReport.Typed {
			report.Metrics.TypedPackages++
		}
		if pkgReport.Error != "" {
			report.Metrics.TypeCheckFailures++
		}
		report.Metrics.Definitions += len(pkgReport.Definitions)
		report.Metrics.References += len(pkgReport.References)
		report.Metrics.Implementations += len(pkgReport.Implementations)
		if *symbol == "" || len(pkgReport.Definitions)+len(pkgReport.References)+len(pkgReport.Implementations) > 0 {
			report.Packages = append(report.Packages, pkgReport)
		}
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		fatalf("encode report: %v", err)
	}
}

func NewAnalyzer(repo string, packages []GoListPackage, exports map[string]string, symbol string, limit int) *Analyzer {
	packageMap := map[string]GoListPackage{}
	for _, pkg := range packages {
		packageMap[pkg.ImportPath] = pkg
	}
	fset := token.NewFileSet()
	analyzer := &Analyzer{
		repo:     repo,
		symbol:   symbol,
		limit:    limit,
		packages: packageMap,
		exports:  exports,
		cache:    map[string]*CheckedPackage{},
		checking: map[string]bool{},
		fallback: importer.ForCompiler(fset, "gc", exportLookup(exports)),
		methods:  map[string][]string{},
	}
	analyzer.indexReceiverMethods()
	return analyzer
}

func goList(repo string) ([]GoListPackage, map[string]string, error) {
	cmd := exec.Command("go", "list", "-deps", "-export", "-json", "./...")
	cmd.Dir = repo
	out, err := cmd.Output()
	if err != nil {
		if exitErr, ok := err.(*exec.ExitError); ok {
			return nil, nil, fmt.Errorf("go list failed: %s", strings.TrimSpace(string(exitErr.Stderr)))
		}
		return nil, nil, fmt.Errorf("go list failed: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(out))
	var packages []GoListPackage
	exports := map[string]string{}
	for {
		var pkg GoListPackage
		if err := dec.Decode(&pkg); err != nil {
			if err == io.EOF {
				break
			}
			return nil, nil, fmt.Errorf("decode go list JSON: %w", err)
		}
		if pkg.Export != "" {
			exports[pkg.ImportPath] = pkg.Export
		}
		if isLocalPackage(repo, pkg) {
			packages = append(packages, pkg)
		}
	}
	sort.Slice(packages, func(i, j int) bool { return packages[i].ImportPath < packages[j].ImportPath })
	return packages, exports, nil
}

func isLocalPackage(repo string, pkg GoListPackage) bool {
	if pkg.Dir == "" || len(pkg.GoFiles) == 0 {
		return false
	}
	rel, err := filepath.Rel(repo, pkg.Dir)
	if err != nil {
		return false
	}
	return rel == "." || (!strings.HasPrefix(rel, "..") && !filepath.IsAbs(rel))
}

func exportLookup(exports map[string]string) func(path string) (io.ReadCloser, error) {
	return func(path string) (io.ReadCloser, error) {
		exportPath := exports[path]
		if exportPath == "" {
			return nil, fmt.Errorf("export data not found for %s", path)
		}
		return os.Open(exportPath)
	}
}

func (a *Analyzer) analyzePackage(importPath string) PackageReport {
	checked := a.check(importPath)
	if checked.goPackage == nil {
		return PackageReport{
			ImportPath: importPath,
			Typed:      false,
			Error:      clampError(checked.err),
		}
	}
	pkg := *checked.goPackage
	report := PackageReport{ImportPath: pkg.ImportPath, Dir: relPath(a.repo, pkg.Dir)}
	files := append([]string{}, pkg.GoFiles...)
	sort.Strings(files)
	report.Files = files
	report.Typed = checked.typed != nil
	report.Error = clampError(checked.err)
	if checked.info == nil || checked.fset == nil {
		return report
	}
	report.Definitions = collectDefinitions(a.repo, checked.fset, checked.info, a.symbol, a.limit)
	report.References = mergeReferences(
		collectReferences(a.repo, checked.fset, checked.info, a.symbol, a.limit),
		collectAstReferences(a.repo, checked.fset, checked.files, a.symbol, a.limit, a.methods),
		a.limit,
	)
	if checked.typed != nil {
		report.Implementations = collectImplementations(a.repo, checked.fset, checked.info, checked.typed, a.symbol, a.limit)
	}
	return report
}

func (a *Analyzer) indexReceiverMethods() {
	for _, pkg := range a.packages {
		fset := token.NewFileSet()
		files := append([]string{}, pkg.GoFiles...)
		sort.Strings(files)
		for _, name := range files {
			path := filepath.Join(pkg.Dir, name)
			file, err := parser.ParseFile(fset, path, nil, 0)
			if err != nil {
				continue
			}
			for _, decl := range file.Decls {
				fn, ok := decl.(*ast.FuncDecl)
				if !ok || fn.Recv == nil || len(fn.Recv.List) == 0 || fn.Name == nil {
					continue
				}
				recv := receiverTypeName(fn.Recv.List[0].Type)
				if recv == "" {
					continue
				}
				target := pkg.ImportPath + "." + recv + "." + fn.Name.Name
				a.methods[fn.Name.Name] = append(a.methods[fn.Name.Name], target)
			}
		}
	}
	for name := range a.methods {
		sort.Strings(a.methods[name])
	}
}

func (a *Analyzer) Import(path string) (*types.Package, error) {
	return a.ImportFrom(path, "", 0)
}

func (a *Analyzer) ImportFrom(path, _ string, _ types.ImportMode) (*types.Package, error) {
	if _, ok := a.packages[path]; ok {
		checked := a.check(path)
		if checked.typed != nil {
			return checked.typed, nil
		}
		return nil, fmt.Errorf("local package %s did not type-check: %s", path, clampError(checked.err))
	}
	return a.fallback.Import(path)
}

func (a *Analyzer) check(importPath string) *CheckedPackage {
	if cached, ok := a.cache[importPath]; ok {
		return cached
	}
	if a.checking[importPath] {
		return &CheckedPackage{err: "import cycle while type-checking " + importPath}
	}
	pkg, ok := a.packages[importPath]
	if !ok {
		return &CheckedPackage{err: "package not found in go list: " + importPath}
	}
	a.checking[importPath] = true
	defer delete(a.checking, importPath)

	checked := &CheckedPackage{goPackage: &pkg}
	checked.fset = token.NewFileSet()
	var parsed []*ast.File
	files := append([]string{}, pkg.GoFiles...)
	sort.Strings(files)
	for _, name := range files {
		path := filepath.Join(pkg.Dir, name)
		file, err := parser.ParseFile(checked.fset, path, nil, parser.ParseComments)
		if err != nil {
			checked.err = appendError(checked.err, fmt.Sprintf("parse %s: %v", name, err))
			continue
		}
		parsed = append(parsed, file)
	}
	if len(parsed) == 0 {
		a.cache[importPath] = checked
		return checked
	}
	checked.files = parsed
	checked.info = &types.Info{
		Types:      map[ast.Expr]types.TypeAndValue{},
		Defs:       map[*ast.Ident]types.Object{},
		Uses:       map[*ast.Ident]types.Object{},
		Implicits:  map[ast.Node]types.Object{},
		Selections: map[*ast.SelectorExpr]*types.Selection{},
		Scopes:     map[ast.Node]*types.Scope{},
	}
	conf := types.Config{
		Importer: a,
		Error: func(err error) {
			checked.err = appendError(checked.err, err.Error())
		},
	}
	typed, err := conf.Check(pkg.ImportPath, checked.fset, parsed, checked.info)
	if err != nil {
		checked.err = appendError(checked.err, err.Error())
	}
	checked.typed = typed
	a.cache[importPath] = checked
	return checked
}

func collectDefinitions(repo string, fset *token.FileSet, info *types.Info, symbol string, limit int) []SymbolFact {
	var facts []SymbolFact
	for ident, obj := range info.Defs {
		if ident == nil || obj == nil {
			continue
		}
		name := qualifiedName(obj)
		if fn, ok := obj.(*types.Func); ok {
			name = qualifiedFuncName(fn)
		}
		if !matches(symbol, obj.Name()) && !matches(symbol, name) {
			continue
		}
		pos := fset.Position(ident.Pos())
		facts = append(facts, SymbolFact{
			Name:      name,
			Kind:      objectKind(obj),
			File:      relPath(repo, pos.Filename),
			Line:      pos.Line,
			Signature: signature(obj),
		})
	}
	sort.Slice(facts, func(i, j int) bool {
		if facts[i].File == facts[j].File {
			return facts[i].Line < facts[j].Line
		}
		return facts[i].File < facts[j].File
	})
	return clamp(facts, limit)
}

func collectReferences(repo string, fset *token.FileSet, info *types.Info, symbol string, limit int) []ReferenceFact {
	var facts []ReferenceFact
	for ident, obj := range info.Uses {
		if ident == nil || obj == nil {
			continue
		}
		target := qualifiedName(obj)
		if fn, ok := obj.(*types.Func); ok {
			target = qualifiedFuncName(fn)
		}
		if !matches(symbol, ident.Name) && !matches(symbol, target) {
			continue
		}
		pos := fset.Position(ident.Pos())
		facts = append(facts, ReferenceFact{
			Name:   ident.Name,
			Kind:   objectKind(obj),
			File:   relPath(repo, pos.Filename),
			Line:   pos.Line,
			Target: target,
		})
	}
	sort.Slice(facts, func(i, j int) bool {
		if facts[i].File == facts[j].File {
			return facts[i].Line < facts[j].Line
		}
		return facts[i].File < facts[j].File
	})
	return clamp(facts, limit)
}

func collectAstReferences(repo string, fset *token.FileSet, files []*ast.File, symbol string, limit int, methods map[string][]string) []ReferenceFact {
	var facts []ReferenceFact
	for _, file := range files {
		imports := importAliases(file)
		localTypes := inferLocalReceiverTypes(file, imports)
		ast.Inspect(file, func(node ast.Node) bool {
			sel, ok := node.(*ast.SelectorExpr)
			if !ok || sel.Sel == nil {
				return true
			}
			if ident, ok := sel.X.(*ast.Ident); ok {
				if importPath, ok := imports[ident.Name]; ok {
					target := importPath + "." + sel.Sel.Name
					if matches(symbol, sel.Sel.Name) || matches(symbol, target) {
						pos := fset.Position(sel.Sel.Pos())
						facts = append(facts, ReferenceFact{
							Name:   sel.Sel.Name,
							Kind:   "ast_imported_selector",
							File:   relPath(repo, pos.Filename),
							Line:   pos.Line,
							Target: target,
						})
					}
				}
			}
			if ident, ok := sel.X.(*ast.Ident); ok {
				receiverType := localTypes[ident.Name]
				for _, target := range methodTargetsForSelector(symbol, sel.Sel.Name, receiverType, methods) {
					pos := fset.Position(sel.Sel.Pos())
					facts = append(facts, ReferenceFact{
						Name:   sel.Sel.Name,
						Kind:   "ast_receiver_method_candidate",
						File:   relPath(repo, pos.Filename),
						Line:   pos.Line,
						Target: target,
					})
				}
			}
			return true
		})
	}
	sort.Slice(facts, func(i, j int) bool {
		if facts[i].File == facts[j].File {
			if facts[i].Line == facts[j].Line {
				return facts[i].Target < facts[j].Target
			}
			return facts[i].Line < facts[j].Line
		}
		return facts[i].File < facts[j].File
	})
	return clamp(facts, limit)
}

func importAliases(file *ast.File) map[string]string {
	aliases := map[string]string{}
	for _, spec := range file.Imports {
		path := strings.Trim(spec.Path.Value, "\"")
		if path == "" || path == "C" {
			continue
		}
		name := filepath.Base(path)
		if spec.Name != nil {
			if spec.Name.Name == "_" || spec.Name.Name == "." {
				continue
			}
			name = spec.Name.Name
		}
		aliases[name] = path
	}
	return aliases
}

func inferLocalReceiverTypes(file *ast.File, imports map[string]string) map[string]string {
	typesByVar := map[string]string{}
	ast.Inspect(file, func(node ast.Node) bool {
		assign, ok := node.(*ast.AssignStmt)
		if !ok {
			return true
		}
		for i, rhs := range assign.Rhs {
			if i >= len(assign.Lhs) {
				continue
			}
			lhs, ok := assign.Lhs[i].(*ast.Ident)
			if !ok || lhs.Name == "_" {
				continue
			}
			typeName := inferredCallReturnType(rhs, imports)
			if typeName != "" {
				typesByVar[lhs.Name] = typeName
			}
		}
		return true
	})
	return typesByVar
}

func inferredCallReturnType(expr ast.Expr, imports map[string]string) string {
	call, ok := expr.(*ast.CallExpr)
	if !ok {
		return ""
	}
	switch fun := call.Fun.(type) {
	case *ast.SelectorExpr:
		if ident, ok := fun.X.(*ast.Ident); ok {
			if _, imported := imports[ident.Name]; imported {
				return constructorReturnType(fun.Sel.Name)
			}
		}
	case *ast.Ident:
		return constructorReturnType(fun.Name)
	}
	return ""
}

func constructorReturnType(name string) string {
	if strings.HasPrefix(name, "New") && len(name) > len("New") {
		return strings.TrimPrefix(name, "New")
	}
	return ""
}

func methodTargetsForSelector(symbol, method, receiverType string, methods map[string][]string) []string {
	if symbol == "" {
		return nil
	}
	parts := strings.Split(symbol, ".")
	if len(parts) < 2 || !strings.EqualFold(parts[len(parts)-1], method) {
		return nil
	}
	typeName := strings.ToLower(parts[len(parts)-2])
	if receiverType == "" || strings.ToLower(receiverType) != typeName {
		return nil
	}
	var targets []string
	for _, target := range methods[method] {
		targetParts := strings.Split(target, ".")
		if len(targetParts) >= 2 && strings.ToLower(targetParts[len(targetParts)-2]) == typeName {
			targets = append(targets, target)
		}
	}
	return targets
}

func mergeReferences(primary, fallback []ReferenceFact, limit int) []ReferenceFact {
	seen := map[string]bool{}
	var merged []ReferenceFact
	for _, fact := range append(primary, fallback...) {
		key := fact.File + ":" + fmt.Sprint(fact.Line) + ":" + fact.Name + ":" + fact.Target
		if seen[key] {
			continue
		}
		seen[key] = true
		merged = append(merged, fact)
	}
	sort.Slice(merged, func(i, j int) bool {
		if merged[i].File == merged[j].File {
			if merged[i].Line == merged[j].Line {
				return merged[i].Target < merged[j].Target
			}
			return merged[i].Line < merged[j].Line
		}
		return merged[i].File < merged[j].File
	})
	return clamp(merged, limit)
}

func collectImplementations(repo string, fset *token.FileSet, info *types.Info, pkg *types.Package, symbol string, limit int) []ImplementsFact {
	var namedTypes []*types.Named
	var interfaces []*types.Named
	var typePositions = map[*types.Named]token.Pos{}
	scope := pkg.Scope()
	for _, name := range scope.Names() {
		obj, ok := scope.Lookup(name).(*types.TypeName)
		if !ok {
			continue
		}
		named, ok := obj.Type().(*types.Named)
		if !ok {
			continue
		}
		namedTypes = append(namedTypes, named)
		typePositions[named] = obj.Pos()
		if _, ok := named.Underlying().(*types.Interface); ok {
			interfaces = append(interfaces, named)
		}
	}
	var facts []ImplementsFact
	for _, typ := range namedTypes {
		if _, isInterface := typ.Underlying().(*types.Interface); isInterface {
			continue
		}
		for _, ifaceNamed := range interfaces {
			iface, ok := ifaceNamed.Underlying().(*types.Interface)
			if !ok || iface.NumMethods() == 0 {
				continue
			}
			if !matches(symbol, typ.Obj().Name()) && !matches(symbol, ifaceNamed.Obj().Name()) {
				continue
			}
			if types.Implements(typ, iface) {
				facts = append(facts, implementationFact(repo, fset, typePositions[typ], typ, ifaceNamed, false))
			} else if types.Implements(types.NewPointer(typ), iface) {
				facts = append(facts, implementationFact(repo, fset, typePositions[typ], typ, ifaceNamed, true))
			}
		}
	}
	_ = info
	sort.Slice(facts, func(i, j int) bool {
		if facts[i].File == facts[j].File {
			return facts[i].Line < facts[j].Line
		}
		return facts[i].File < facts[j].File
	})
	return clamp(facts, limit)
}

func implementationFact(repo string, fset *token.FileSet, pos token.Pos, typ, iface *types.Named, pointer bool) ImplementsFact {
	position := fset.Position(pos)
	return ImplementsFact{
		Type:      qualifiedType(typ),
		Interface: qualifiedType(iface),
		File:      relPath(repo, position.Filename),
		Line:      position.Line,
		Pointer:   pointer,
	}
}

func qualifiedName(obj types.Object) string {
	if obj == nil || obj.Pkg() == nil {
		return ""
	}
	if obj.Name() == "" {
		return obj.Pkg().Path()
	}
	return obj.Pkg().Path() + "." + obj.Name()
}

func qualifiedFuncName(fn *types.Func) string {
	if fn == nil {
		return ""
	}
	base := qualifiedName(fn)
	sig, ok := fn.Type().(*types.Signature)
	if !ok || sig.Recv() == nil {
		return base
	}
	recv := receiverTypeFromType(sig.Recv().Type())
	if recv == "" || fn.Pkg() == nil {
		return base
	}
	return fn.Pkg().Path() + "." + recv + "." + fn.Name()
}

func receiverTypeFromType(typ types.Type) string {
	switch t := typ.(type) {
	case *types.Pointer:
		return receiverTypeFromType(t.Elem())
	case *types.Named:
		if t.Obj() != nil {
			return t.Obj().Name()
		}
	}
	value := typ.String()
	if idx := strings.LastIndex(value, "."); idx >= 0 && idx+1 < len(value) {
		return strings.TrimPrefix(value[idx+1:], "*")
	}
	return strings.TrimPrefix(value, "*")
}

func receiverTypeName(expr ast.Expr) string {
	switch value := expr.(type) {
	case *ast.Ident:
		return value.Name
	case *ast.StarExpr:
		return receiverTypeName(value.X)
	case *ast.SelectorExpr:
		if value.Sel != nil {
			return value.Sel.Name
		}
	}
	return ""
}

func qualifiedType(named *types.Named) string {
	if named == nil || named.Obj() == nil {
		return ""
	}
	return qualifiedName(named.Obj())
}

func objectKind(obj types.Object) string {
	switch obj.(type) {
	case *types.Func:
		return "function"
	case *types.TypeName:
		return "type"
	case *types.Var:
		return "variable"
	case *types.Const:
		return "constant"
	case *types.PkgName:
		return "package"
	case *types.Label:
		return "label"
	default:
		return fmt.Sprintf("%T", obj)
	}
}

func signature(obj types.Object) string {
	if obj == nil || obj.Type() == nil {
		return ""
	}
	return obj.Type().String()
}

func appendError(existing, next string) string {
	next = strings.TrimSpace(next)
	if next == "" {
		return existing
	}
	next = clampError(next)
	if existing == "" {
		return next
	}
	if strings.Contains(existing, next) {
		return existing
	}
	return existing + "; " + next
}

func clampError(value string) string {
	const max = 700
	value = strings.TrimSpace(value)
	if len(value) <= max {
		return value
	}
	return value[:max] + "...[truncated]"
}

func matches(symbol, value string) bool {
	if symbol == "" {
		return true
	}
	return strings.Contains(strings.ToLower(value), strings.ToLower(symbol))
}

func relPath(repo, value string) string {
	if value == "" {
		return ""
	}
	rel, err := filepath.Rel(repo, value)
	if err != nil {
		return filepath.ToSlash(value)
	}
	return filepath.ToSlash(rel)
}

func clamp[T any](items []T, limit int) []T {
	if limit <= 0 || len(items) <= limit {
		return items
	}
	return items[:limit]
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", args...)
	os.Exit(1)
}
