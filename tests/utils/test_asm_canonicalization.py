import pytest
from src.utils.asm_dist import canonicalize_assembly, calculate_normalized_edit_distance


class TestAssemblyCanonicalication:
    """Test assembly canonicalization to ensure assembly and disassembly produce the same result."""
    
    @pytest.fixture
    def state_idle_assembly(self):
        """Assembly code for StateIdle function from GCC."""
        return """.file	"tmpglu28lyi.c"
	.text
	.type	StateIdle, @function
StateIdle:
.LFB0:
	.cfi_startproc
	endbr64
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movl	%edi, -0x4(%rbp)
	movq	%rsi, -0x10(%rbp)
	movq	-0x10(%rbp), %rax
	movl	-0x4(%rbp), %edx
	movl	%edx, (%rax)
	nop
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE0:
	.size	StateIdle, .-StateIdle
	.ident	"GCC: (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"
	.section	.note.GNU-stack,"",@progbits
	.section	.note.gnu.property,"a"
	.align 8
	.long	1f - 0f
	.long	4f - 1f
	.long	5
0:
	.string	"GNU"
1:
	.align 8
	.long	0xc0000002
	.long	3f - 2f
2:
	.long	0x3
3:
	.align 8
4:"""

    @pytest.fixture
    def state_idle_disassembly(self):
        """Disassembly code for StateIdle function from objdump."""
        return """/tmp/decompile_irlfwnqr/decompile_target:     file format elf64-x86-64


Disassembly of section .init:

Disassembly of section .plt:

Disassembly of section .plt.got:

Disassembly of section .text:

0000000000001129 <StateIdle>:
    1129:	f3 0f 1e fa          	endbr64 
    112d:	55                   	push   %rbp
    112e:	48 89 e5             	mov    %rsp,%rbp
    1131:	89 7d fc             	mov    %edi,-0x4(%rbp)
    1134:	48 89 75 f0          	mov    %rsi,-0x10(%rbp)
    1138:	48 8b 45 f0          	mov    -0x10(%rbp),%rax
    113c:	8b 55 fc             	mov    -0x4(%rbp),%edx
    113f:	89 10                	mov    %edx,(%rax)
    1141:	90                   	nop
    1142:	5d                   	pop    %rbp
    1143:	c3                   	ret    

Disassembly of section .fini:"""
    
    def test_state_idle_assembly_disassembly_canonicalization(self, state_idle_assembly, state_idle_disassembly):
        """Test that StateIdle assembly and disassembly canonicalize to the same result."""
        
        # Canonicalize both
        canonicalized_assembly = canonicalize_assembly(state_idle_assembly, func_name="StateIdle")
        canonicalized_disassembly = canonicalize_assembly(state_idle_disassembly, func_name="StateIdle")
        
        # Print for debugging
        print("\nCanonicalized Assembly:")
        print(repr(canonicalized_assembly))
        print("\nCanonicalized Disassembly:")
        print(repr(canonicalized_disassembly))
        
        # They should be identical after canonicalization
        assert canonicalized_assembly == canonicalized_disassembly, \
            f"Assembly and disassembly should canonicalize to the same result.\n" \
            f"Assembly: {repr(canonicalized_assembly)}\n" \
            f"Disassembly: {repr(canonicalized_disassembly)}"
    
    def test_state_idle_edit_distance_is_zero(self, state_idle_assembly, state_idle_disassembly):
        """Test that the normalized edit distance between assembly and disassembly is zero."""
        
        # Calculate normalized edit distance
        distance = calculate_normalized_edit_distance(state_idle_assembly, state_idle_disassembly, func_name="StateIdle")
        
        print(f"\nNormalized edit distance: {distance}")
        
        # Distance should be 0 (identical after canonicalization)
        assert distance == 0.0, f"Edit distance should be 0, but got {distance}"
    
    def test_canonicalization_without_function_name(self):
        """Test canonicalization without specifying a function name (processes entire input)."""
        
        # Simple assembly snippet
        assembly = """endbr64
	pushq	%rbp
	movq	%rsp, %rbp
	movl	%edi, -0x4(%rbp)
	movq	%rsi, -0x10(%rbp)
	popq	%rbp
	ret"""

        # Same instructions but in disassembly format
        disassembly = """1129:	f3 0f 1e fa          	endbr64 
112d:	55                   	push   %rbp
112e:	48 89 e5             	mov    %rsp,%rbp
1131:	89 7d fc             	mov    %edi,-0x4(%rbp)
1134:	48 89 75 f0          	mov    %rsi,-0x10(%rbp)
1142:	5d                   	pop    %rbp
1143:	c3                   	ret"""

        # Canonicalize both without function name
        canonicalized_assembly = canonicalize_assembly(assembly)
        canonicalized_disassembly = canonicalize_assembly(disassembly)
        
        print("\nCanonicalized Assembly (no func name):")
        print(repr(canonicalized_assembly))
        print("\nCanonicalized Disassembly (no func name):")
        print(repr(canonicalized_disassembly))
        
        # They should be very similar (may differ in instruction format but same semantics)
        distance = calculate_normalized_edit_distance(assembly, disassembly)
        print(f"\nEdit distance: {distance}")
        
        # The distance should be very low (close to 0)
        assert distance < 0.1, f"Edit distance should be very low, but got {distance}" 