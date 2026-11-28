// With -DMODEL_LINKED -DMODEL_FILE=\"path\", embeds the model file in the kernel image.
// Without -DMODEL_LINKED this file is empty and the firmware loads the model instead.
#ifdef MODEL_LINKED
#ifndef MODEL_FILE
#error MODEL_LINKED needs -DMODEL_FILE=\"path/to/model.bin\"
#endif
.section .model, "a"
.balign 64
.incbin MODEL_FILE
#endif
