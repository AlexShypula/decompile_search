"""
Unit tests for the get_full_function_name function in byte_dist.py.

These tests verify correct extraction of function names from C source code.
"""
import pytest
from pathlib import Path
from src.utils.byte_dist import get_full_function_name

# Test data directory
TEST_DATA_DIR = Path(__file__).parent.parent / "data" / "example_code"


class TestGetFullFunctionName:
    """Tests for get_full_function_name function."""

    # =========================================================================
    # Test existing example files extract correct function names
    # =========================================================================

    def test_byte_dist_ex_0_extracts_pt1FilterApply3(self):
        """Test that byte_dist_ex_0.c extracts function name 'pt1FilterApply3'."""
        file_path = TEST_DATA_DIR / "byte_dist_ex_0.c"
        with open(file_path, 'rb') as f:
            source_code = f.read()
        
        result = get_full_function_name(source_code)
        assert result == "pt1FilterApply3", (
            f"Expected 'pt1FilterApply3', got '{result}'"
        )

    def test_byte_dist_ex_2_extracts_hpgs_reader_set_fixed_page(self):
        """Test that byte_dist_ex_2.c extracts function name 'hpgs_reader_set_fixed_page'."""
        file_path = TEST_DATA_DIR / "byte_dist_ex_2.c"
        with open(file_path, 'rb') as f:
            source_code = f.read()
        
        result = get_full_function_name(source_code)
        assert result == "hpgs_reader_set_fixed_page", (
            f"Expected 'hpgs_reader_set_fixed_page', got '{result}'"
        )

    def test_byte_dist_ex_0_canon_extracts_DECOMPILED_FUNC(self):
        """Test that byte_dist_ex_0_canon.c extracts function name 'DECOMPILED_FUNC'."""
        file_path = TEST_DATA_DIR / "byte_dist_ex_0_canon.c"
        with open(file_path, 'rb') as f:
            source_code = f.read()
        
        result = get_full_function_name(source_code)
        assert result == "DECOMPILED_FUNC", (
            f"Expected 'DECOMPILED_FUNC', got '{result}'"
        )

    def test_byte_dist_ex_2_canon_extracts_DECOMPILED_FUNC(self):
        """Test that byte_dist_ex_2_canon.c extracts function name 'DECOMPILED_FUNC'."""
        file_path = TEST_DATA_DIR / "byte_dist_ex_2_canon.c"
        with open(file_path, 'rb') as f:
            source_code = f.read()
        
        result = get_full_function_name(source_code)
        assert result == "DECOMPILED_FUNC", (
            f"Expected 'DECOMPILED_FUNC', got '{result}'"
        )

    # =========================================================================
    # Test simple valid function definitions
    # =========================================================================

    def test_simple_function_definition(self):
        """Test extraction from a simple function definition."""
        source_code = b"""
int add(int a, int b) {
    return a + b;
}
"""
        result = get_full_function_name(source_code)
        assert result == "add", f"Expected 'add', got '{result}'"

    def test_void_function(self):
        """Test extraction from a void function."""
        source_code = b"""
void do_nothing(void) {
    return;
}
"""
        result = get_full_function_name(source_code)
        assert result == "do_nothing", f"Expected 'do_nothing', got '{result}'"

    def test_pointer_return_type(self):
        """Test extraction from a function with pointer return type."""
        source_code = b"""
int *get_ptr(int *p) {
    return p;
}
"""
        result = get_full_function_name(source_code)
        assert result == "get_ptr", f"Expected 'get_ptr', got '{result}'"

    # =========================================================================
    # Test syntactically incorrect code returns None
    # =========================================================================

    def test_syntactically_incorrect_missing_brace(self):
        """Test that missing closing brace returns None in strict mode."""
        source_code = b"""
int broken_func(int x) {
    return x + 1;
// missing closing brace
"""
        result = get_full_function_name(source_code, strict=True)
        assert result is None, (
            f"Expected None for syntactically incorrect code in strict mode, got '{result}'"
        )

    def test_syntactically_incorrect_garbage(self):
        """Test that complete garbage returns None in strict mode."""
        source_code = b"this is not valid C code at all { {{ }} }"
        result = get_full_function_name(source_code, strict=True)
        assert result is None, (
            f"Expected None for garbage input in strict mode, got '{result}'"
        )

    def test_syntactically_incorrect_incomplete_function(self):
        """Test that incomplete function signature returns None in strict mode."""
        source_code = b"""
int incomplete_func(int a, 
"""
        result = get_full_function_name(source_code, strict=True)
        assert result is None, (
            f"Expected None for incomplete function signature in strict mode, got '{result}'"
        )

    # =========================================================================
    # Test no function definitions returns None
    # =========================================================================

    def test_no_function_definitions_empty(self):
        """Test that empty source returns None."""
        source_code = b""
        result = get_full_function_name(source_code)
        assert result is None, f"Expected None for empty source, got '{result}'"

    def test_no_function_definitions_only_declarations(self):
        """Test that only function declarations (no definitions) returns None."""
        source_code = b"""
int add(int a, int b);
void do_something(void);
int *get_pointer(int *p);
"""
        result = get_full_function_name(source_code)
        assert result is None, (
            f"Expected None for only function declarations, got '{result}'"
        )

    def test_no_function_definitions_only_types(self):
        """Test that only type definitions returns None."""
        source_code = b"""
typedef int MyInt;
struct Point { int x; int y; };
typedef struct Point Point_t;
#define MAX_SIZE 100
"""
        result = get_full_function_name(source_code)
        assert result is None, (
            f"Expected None for only type definitions, got '{result}'"
        )

    def test_no_function_definitions_only_variables(self):
        """Test that only variable declarations returns None."""
        source_code = b"""
int global_var = 42;
static const char *message = "hello";
"""
        result = get_full_function_name(source_code)
        assert result is None, (
            f"Expected None for only variable declarations, got '{result}'"
        )

    # =========================================================================
    # Test two function definitions returns the first one
    # =========================================================================

    def test_two_function_definitions_returns_first(self):
        """Test that with two function definitions, the first one is returned."""
        source_code = b"""
int first_function(int x) {
    return x * 2;
}

int second_function(int y) {
    return y + 1;
}
"""
        result = get_full_function_name(source_code)
        assert result == "first_function", (
            f"Expected 'first_function' (the first one), got '{result}'"
        )

    def test_three_function_definitions_returns_first(self):
        """Test that with three function definitions, the first one is returned."""
        source_code = b"""
void alpha(void) { }
int beta(int n) { return n; }
char *gamma(char *s) { return s; }
"""
        result = get_full_function_name(source_code)
        assert result == "alpha", (
            f"Expected 'alpha' (the first one), got '{result}'"
        )

    def test_multiple_functions_with_declarations_returns_first_definition(self):
        """Test that declarations are ignored and first definition is returned."""
        source_code = b"""
int forward_declared(int x);  // declaration only

int actual_first(int a) {
    return a;
}

int forward_declared(int x) {  // definition
    return x * x;
}
"""
        result = get_full_function_name(source_code)
        assert result == "actual_first", (
            f"Expected 'actual_first' (first definition, not declaration), got '{result}'"
        )

    # =========================================================================
    # Test edge cases
    # =========================================================================

    def test_function_with_static_modifier(self):
        """Test extraction from a static function."""
        source_code = b"""
static int helper(int x) {
    return x + 1;
}
"""
        result = get_full_function_name(source_code)
        assert result == "helper", f"Expected 'helper', got '{result}'"

    def test_function_with_inline_modifier(self):
        """Test extraction from an inline function."""
        source_code = b"""
inline int fast_add(int a, int b) {
    return a + b;
}
"""
        result = get_full_function_name(source_code)
        assert result == "fast_add", f"Expected 'fast_add', got '{result}'"

    def test_function_with_complex_return_type(self):
        """Test extraction from a function with complex return type."""
        source_code = b"""
struct Point *create_point(int x, int y) {
    return NULL;
}
"""
        result = get_full_function_name(source_code)
        assert result == "create_point", f"Expected 'create_point', got '{result}'"

    def test_function_with_underscore_name(self):
        """Test extraction from a function with underscores in name."""
        source_code = b"""
int __internal_helper__(int x) {
    return x;
}
"""
        result = get_full_function_name(source_code)
        assert result == "__internal_helper__", (
            f"Expected '__internal_helper__', got '{result}'"
        )

    def test_function_with_comments(self):
        """Test extraction ignores comments."""
        source_code = b"""
/* This is a comment */
// Another comment
int real_function(int x) {
    // comment inside
    return x;
}
"""
        result = get_full_function_name(source_code)
        assert result == "real_function", f"Expected 'real_function', got '{result}'"

