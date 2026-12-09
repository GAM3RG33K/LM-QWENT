#include "ngram.h"

#include <assert.h>
#include <stddef.h>
#include <string.h>

/* Golden rows generated with the Transformers shift/XOR/remainder rules
 * using the pinned BF16 checkpoint's stored PLE constants.
 * https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
 */
int main(void)
{
    const lmq_ngram_config config = {
        .vocab_size = 248320, .eos = 248044,
        .multipliers = {23703573157769, 20109073645365, 8052911324071},
        .head_sizes = {
            10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
        },
    };
    const uint32_t tokens[] = {42, 99, 7, 248044, 123, 456, 248319};
    const uint64_t expected[][LMQ_NGRAM_HEADS] = {
        {5998820, 14601799, 24612208, 37333136, 42379258, 50490979, 65956499, 74891934,
         89619142, 92046996, 108749534, 110789850, 124470921, 136329843, 141801273, 152159428},
        {9794629, 12793134, 24056959, 30028940, 46021742, 57800139, 62722265, 70554496,
         89301736, 98704978, 105536233, 110687384, 123124387, 134763025, 142829565, 155761575},
        {4109084, 18412233, 20176133, 31515163, 42867927, 59685967, 65153092, 73364288,
         83572224, 98983997, 105226590, 110643594, 127868647, 136903057, 145838067, 158436361},
        {9035993, 15574605, 24721877, 36031353, 45439703, 54392516, 69117386, 70362734,
         85248840, 97881714, 101179572, 110745716, 126752485, 134843899, 141757128, 159715226},
        {4154896, 13147898, 25267196, 37052089, 41147020, 56930005, 69772042, 75382505,
         85950346, 95297762, 102767173, 111732985, 121316684, 138057852, 147179792, 159195023},
        {391958, 18817272, 22452302, 30277968, 48188931, 50184296, 68229669, 78388210,
         81022289, 95862056, 108968295, 119533069, 129179071, 139814693, 146564660, 151570468},
        {7924772, 11259747, 21075084, 30366647, 47740987, 57577910, 64658982, 74706390,
         85599340, 94635782, 107128134, 113086722, 127612506, 136345804, 147261244, 153376801},
    };
    lmq_ngram_history history = {config.eos, config.eos};
    uint64_t rows[LMQ_NGRAM_HEADS];
    for (size_t i = 0; i < sizeof(tokens) / sizeof(tokens[0]); ++i) {
        lmq_ngram_history saved = history;
        assert(lmq_ngram_step(&config, &history, tokens[i], rows));
        assert(memcmp(rows, expected[i], sizeof(rows)) == 0);
        history = saved;
        assert(!lmq_ngram_step(&config, &history, config.vocab_size, rows));
        assert(history.previous == saved.previous && history.older == saved.older);
        assert(lmq_ngram_step(&config, &history, tokens[i], rows));
        assert(memcmp(rows, expected[i], sizeof(rows)) == 0);
    }
    return 0;
}
