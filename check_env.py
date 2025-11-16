"""
Check if the environment is properly set up for running HMV-Haar-GNN

This script verifies that all required dependencies are installed
and can be imported correctly.
"""

import sys

def check_python_version():
    """Check if Python version is compatible"""
    print("Checking Python version...", end=" ")
    version = sys.version_info
    if version.major == 3 and version.minor >= 7:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor}.{version.micro}")
        print("  Required: Python >= 3.7")
        return False


def check_dependency(name, package=None, min_version=None):
    """Check if a dependency is installed"""
    if package is None:
        package = name
    
    print(f"Checking {name}...", end=" ")
    try:
        module = __import__(package)
        version = getattr(module, '__version__', 'unknown')
        print(f"✓ {version}")
        return True
    except ImportError:
        print(f"✗ Not installed")
        return False


def check_local_modules():
    """Check if local modules can be imported"""
    print("\nChecking local modules...")
    
    modules = [
        ('src', 'Main package'),
        ('src.models', 'Models module'),
        ('src.layers', 'Layers module'),
        ('src.data', 'Data module'),
        ('src.utils', 'Utils module'),
    ]
    
    all_ok = True
    for module_name, description in modules:
        print(f"  {description}...", end=" ")
        try:
            __import__(module_name)
            print("✓")
        except ImportError as e:
            print(f"✗ ({e})")
            all_ok = False
    
    return all_ok


def main():
    """Main check function"""
    print("=" * 60)
    print("HMV-Haar-GNN Environment Check")
    print("=" * 60)
    print()
    
    # Check Python version
    python_ok = check_python_version()
    print()
    
    # Check core dependencies
    print("Checking core dependencies...")
    deps_ok = True
    
    core_deps = [
        ('PyTorch', 'torch'),
        ('NumPy', 'numpy'),
        ('SciPy', 'scipy'),
        ('scikit-learn', 'sklearn'),
        ('Matplotlib', 'matplotlib'),
        ('Pandas', 'pandas'),
        ('PyYAML', 'yaml'),
        ('tqdm', 'tqdm'),
    ]
    
    for name, package in core_deps:
        if not check_dependency(name, package):
            deps_ok = False
    
    print()
    
    # Check optional dependencies
    print("Checking optional dependencies...")
    
    optional_deps = [
        ('PyTorch Geometric', 'torch_geometric'),
        ('NetworkX', 'networkx'),
        ('Seaborn', 'seaborn'),
        ('Plotly', 'plotly'),
    ]
    
    for name, package in optional_deps:
        check_dependency(name, package)
    
    print()
    
    # Check local modules
    local_ok = check_local_modules()
    
    print()
    print("=" * 60)
    
    # Summary
    if python_ok and deps_ok and local_ok:
        print("✓ All checks passed! Environment is ready.")
        print()
        print("You can now run:")
        print("  python example.py")
        print("  python train.py --config experiments/configs/default.yaml")
        return 0
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        print()
        if not deps_ok:
            print("To install missing dependencies:")
            print("  pip install -r requirements.txt")
        if not local_ok:
            print("To install the package:")
            print("  pip install -e .")
        return 1
    

if __name__ == '__main__':
    sys.exit(main())
