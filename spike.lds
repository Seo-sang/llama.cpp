OUTPUT_ARCH( "riscv" )

ENTRY(_start)

SECTIONS
{
	__ehdr_start = .;
	. = 0x10110000;
	.text : { *(.text) }
	.data : { *(.data) }
}

