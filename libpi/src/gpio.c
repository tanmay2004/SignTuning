/*
 * Implement the following routines to set GPIO pins to input or 
 * output, and to read (input) and write (output) them.
 *  1. DO NOT USE loads and stores directly: only use GET32 and 
 *    PUT32 to read and write memory.  See <start.S> for thier
 *    definitions.
 *  2. DO USE the minimum number of such calls.
 * (Both of these matter for the next lab.)
 *
 * See <rpi.h> in this directory for the definitions.
 *  - we use <gpio_panic> to try to catch errors.  For lab 2
 *    it only infinite loops since we don't have <printk>
 */
#include "rpi.h"

// See broadcomm documents for magic addresses and magic values.
//
// If you pass addresses as:
//  - pointers use put32/get32.
//  - integers: use PUT32/GET32.
//  semantics are the same.
enum {
    // Max gpio pin number.
    GPIO_MAX_PIN = 53,

    GPIO_BASE = 0x20200000,
    gpio_set0  = (GPIO_BASE + 0x1C),
    gpio_clr0  = (GPIO_BASE + 0x28),
    gpio_lev0  = (GPIO_BASE + 0x34)

    // <you will need other values from BCM2835!>
};

// NOTE: fsel0, fsel1, fsel2 are contiguous in memory, so you
// can (and should) use ptr calculations versus if-statements!
void gpio_set_function(unsigned pin, gpio_func_t func) {
    if (pin > GPIO_MAX_PIN)
        gpio_panic("illegal pin=%d\n", pin);
    if ((func & 0b111) != func)
        gpio_panic("illegal func=%x\n", func);
    
    unsigned CURR_FSEL = GPIO_BASE + 4 * (pin / 10);
    unsigned shift = 3 * (pin % 10);
    unsigned mask = 0b111 << shift;

    unsigned value = GET32(CURR_FSEL);
    value &= ~mask;
    value |= (func << shift);
    PUT32(CURR_FSEL, value);
}

// set <pin> to be an output pin.
void gpio_set_output(unsigned pin) {
    gpio_set_function(pin, 1);
}

// Set GPIO <pin> = on.
void gpio_set_on(unsigned pin) {
    if(pin > GPIO_MAX_PIN)
        gpio_panic("illegal pin=%d\n", pin);

    // NOTE: 
    //  - If you want to be slick, you can exploit the fact that 
    //    SET0/SET1 are contiguous in memory.
    unsigned CURR_GPSET = gpio_set0 + (4 * (pin / 32));
    unsigned value = 1 << (pin % 32);
    PUT32(CURR_GPSET, value);
}

// Set GPIO <pin> = off
void gpio_set_off(unsigned pin) {
    if(pin > GPIO_MAX_PIN)
        gpio_panic("illegal pin=%d\n", pin);

    // NOTE: 
    //  - If you want to be slick, you can exploit the fact that 
    //    CLR0/CLR1 are contiguous in memory.
    unsigned CURR_GPCLR = gpio_clr0 + (4 * (pin / 32));
    unsigned value = 1 << (pin % 32);
    PUT32(CURR_GPCLR, value);
}

// Set <pin> to <v> (v \in {0,1})
void gpio_write(unsigned pin, unsigned v) {
    if(v)
        gpio_set_on(pin);
    else
        gpio_set_off(pin);
}

// set <pin> = input.
void gpio_set_input(unsigned pin) {
    gpio_set_function(pin, 0);
}

// Return 1 if <pin> is on, 0 if not.
int gpio_read(unsigned pin) {
    unsigned v = 0;

    if(pin > GPIO_MAX_PIN)
        gpio_panic("illegal pin=%d\n", pin);
    
    unsigned CURR_GPLEV = gpio_lev0 + (4 * (pin / 32));
    unsigned value = GET32(CURR_GPLEV);

    return (value >> (pin % 32)) & 1;
}
