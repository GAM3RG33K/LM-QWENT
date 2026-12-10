#ifndef LMQ_SETUP_H
#define LMQ_SETUP_H

/* lmq setup: checks the machine (Apple silicon, macOS, Xcode command-line tools, Python for the download) and the disk space the model and its caches
 * need, with the breakdown. Without --auto it returns LMQ_SETUP_FORM so that main continues with the questions about the model folder and the defaults;
 * with --auto it does everything itself (download the model, save the lmq-modelfile, optionally warm up the coding tools) and returns an exit code;
 * with --check it only reports. See docs/SERVER.md and the README. */
#define LMQ_SETUP_FORM (-1)
int lmq_setup(int argc, char **argv);

#endif
