import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--video-path', type=str, default='./DanceSport/vst_feature_dancesport')
parser.add_argument('--audio-path', type=str, default='./DanceSport/ast_feature_dancesport')
parser.add_argument('--clip-num', type=int, default=95)

parser.add_argument('--train-label-path', type=str, default='./DanceSport/dancesport_train_event_disjoint.json')
parser.add_argument('--test-label-path', type=str, default='./DanceSport/dancesport_test_event_disjoint.json')

parser.add_argument('--action-type', type=str, default='Total')
parser.add_argument('--score-type', type=str, default='Total_Score')

parser.add_argument('--model-name', type=str, default='action_net', help='name used to save model and logs')
parser.add_argument("--ckpt", default=None, help="ckpt for pretrained model")
parser.add_argument("--test", action='store_true', help="only evaluate, don't train")

parser.add_argument('--epoch', type=int, default=300)
parser.add_argument('--batch', type=int, default=64)
parser.add_argument('--lr', type=float, default=4e-4)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--weight-decay', type=float, default=1e-4)

parser.add_argument('--optim', type=str, default='adam')

parser.add_argument("--lr-decay", type=str, default=None, help='use what decay scheduler')
parser.add_argument("--decay-rate", type=float, default=0.1, help="lr decay rate")
parser.add_argument("--warmup", type=int, default=0, help="warmup epoch")
parser.add_argument("--use_pe", type=int, default=0)
parser.add_argument('--in_dim', type=int, default=1024)
parser.add_argument('--hidden_dim', type=int, default=256)
parser.add_argument('--n_head', type=int, default=1)
parser.add_argument('--n_encoder', type=int, default=1)
parser.add_argument('--n_decoder', type=int, default=1)
parser.add_argument('--n_query', type=int, default=6)
parser.add_argument('--n_text_1', type=int, default=121)
parser.add_argument('--n_text_2', type=int, default=45)
parser.add_argument('--n_text_3', type=int, default=59)
parser.add_argument('--k_num', type=int, default=25)

parser.add_argument('--alpha', type=float, default=1.0)
parser.add_argument('--margin', type=float, default=1.0)
parser.add_argument('--alpha_ce', type=float, default=0.01)
parser.add_argument('--alpha_mse', type=float, default=10)
parser.add_argument('--alpha_ttl', type=float, default=64)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--dropout', type=float, default=0.3)

# CLIP
parser.add_argument('--ARCH', type=str, default='ViT-B/16')
parser.add_argument('--DROP_PATH_RATE', type=float, default=0.)
parser.add_argument("--RETRAINED", type=bool, default=None)
parser.add_argument("--FIX_TEXT", type=bool, default=True)
parser.add_argument("--MULTI_VIEW_INFERENCE", type=bool, default=True)
parser.add_argument("--ZS_EVAL", type=bool, default=False)
parser.add_argument('--USE', type=str, default='both')
parser.add_argument("--PROMPT_MODEL", type=bool, default=False)
parser.add_argument('--N_CTX_VISION', type=int, default=0)
parser.add_argument('--N_CTX_TEXT', type=int, default=0)
parser.add_argument('--CTX_INIT', type=str, default=None)
parser.add_argument('--PROMPT_DEPTH_VISION', type=int, default=0)
parser.add_argument('--PROMPT_DEPTH_TEXT', type=int, default=1)
parser.add_argument('--pretrained_clip_weight', type=str,
                    default='./weights/k400_clip_complete_finetuned_30_epochs.pth')
parser.add_argument('--action_list', type=str, default='./action-label-Dance.csv')
parser.add_argument('--score_range', type=int, default=None)
