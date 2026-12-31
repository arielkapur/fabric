// Note: dupe file and remove comments before exec
_set_pixel:
strw1(x0)
// Str is store register instruction, w1 is 32-bit register, x0 (destination phrase) holds memory address
ret
// register is tiny cpu storage - x-reg holds 64 bits, w-reg holds 32.
// x0 here is a 64 bit address and w1 here is 32-bit value we want to store.

