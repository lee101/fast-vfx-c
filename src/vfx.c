#define _POSIX_C_SOURCE 200809L

#include "vfx.h"
#include "vfx_cuda.h"

#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
#include <libavutil/mathematics.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libavutil/time.h>

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Pipeline
 * --------
 * One NVENC session encoding at the p7/hq preset is the throughput ceiling of
 * this service: NVDEC decodes and the CUDA kernel quantizes several times
 * faster than one session can encode. Current NVIDIA GPUs carry two or three
 * NVENC engines, and even one engine interleaves several sessions better than
 * it runs one, so the video is split at input keyframes into chunks. Each
 * worker thread owns a demuxer, an NVDEC decoder, a CUDA stream and an NVENC
 * session and pulls chunks in order from a shared counter. Every chunk starts
 * with a forced IDR so the concatenated bitstream is decodable; the main
 * thread muxes chunks in order and interleaves remuxed audio.
 *
 * Per frame there is no host synchronization: NVDEC's surface copy, the fused
 * copy+quantize kernel and NVENC's input read are ordered on the worker's
 * CUDA stream.
 */

enum {
    MAX_SESSIONS = 8,
    DEFAULT_SESSIONS = 3,
    MAX_CHUNK_SECONDS = 30,
};
static const double SESSION_PAYBACK_SECONDS = 0.4;

typedef struct {
    AVPacket **items;
    size_t count;
    size_t capacity;
} PacketList;

typedef struct {
    int64_t seek_ts;    /* demuxer timestamp of the chunk's first keyframe */
    int64_t start_pts;  /* first display pts in the chunk (INT64_MIN for chunk 0) */
    int64_t end_pts;    /* first pts of the next chunk (INT64_MAX for the last) */
    PacketList packets; /* encoded output, encoder time base */
    unsigned long frames;
    int owner;
    int done;
} Chunk;

struct Job;

typedef struct {
    struct Job *job;
    int index;
    pthread_t thread;
    int thread_started;
    int state; /* 0 opening, 1 ready, -1 unusable */
    AVFormatContext *input;
    AVCodecContext *decoder;
    AVCodecContext *encoder;
    AVBufferRef *device; /* one CUDA stream orders NVDEC, the kernel and NVENC */
    AVBufferRef *frames;
    AVPacket *packet;
    AVPacket *encoded;
    AVFrame *decoded;
    AVFrame *work;
    int decoder_used;
    int force_key;
    int pending_chunk; /* oldest chunk this worker may still owe packets to */
    int64_t time_decode, time_encode_send, time_encode_receive; /* FAST_VFX_PROFILE, us */
    char error[512];
} Worker;

typedef struct Job {
    const char *input_path;
    int levels;
    const AVCodec *decoder_codec;
    const AVCodec *encoder_codec;
    const AVCodecParameters *video_par;
    AVRational time_base;
    AVRational framerate;
    int video_in;
    int global_header;
    int trace;
    int profile;
    int64_t started;
    Chunk *chunks;
    int chunk_count;
    int session_count; /* sessions the plan wants */
    int next_chunk;
    Worker workers[MAX_SESSIONS];
    int worker_count;
    pthread_mutex_t lock;
    pthread_cond_t changed;
    Worker *lead;    /* first session to open; its sequence header is the stream's */
    int opened;      /* sessions that finished opening, successfully or not */
    int ready_count;
    int abort;
    char error[1024];
} Job;

typedef struct {
    AVFormatContext *input;
    AVFormatContext *audio;
    AVFormatContext *output;
    AVPacket *audio_packet;
    int audio_pending;
    int audio_done;
    int video_out;
    int *stream_map;
    Job job;
    char *error;
    size_t error_size;
} Pipeline;

/* ---------------------------------------------------------------- utils */

static int format_error(char *out, size_t out_size, int code, const char *format, va_list args) {
    char detail[AV_ERROR_MAX_STRING_SIZE] = {0};
    size_t used;
    if (out_size == 0) return -1;
    (void)vsnprintf(out, out_size, format, args);
    used = strlen(out);
    if (code < 0 && used + 3 < out_size) {
        av_strerror(code, detail, sizeof(detail));
        (void)snprintf(out + used, out_size - used, ": %s", detail);
    }
    return -1;
}

static int fail(Pipeline *p, int code, const char *format, ...) {
    va_list args;
    va_start(args, format);
    (void)format_error(p->error, p->error_size, code, format, args);
    va_end(args);
    return -1;
}

static int worker_fail(Worker *w, int code, const char *format, ...) {
    va_list args;
    va_start(args, format);
    (void)format_error(w->error, sizeof(w->error), code, format, args);
    va_end(args);
    return -1;
}

static int packet_list_push(PacketList *list, AVPacket *packet) {
    if (list->count == list->capacity) {
        size_t capacity = list->capacity ? list->capacity * 2 : 256;
        AVPacket **grown = realloc(list->items, capacity * sizeof(*grown));
        if (grown == NULL) return AVERROR(ENOMEM);
        list->items = grown;
        list->capacity = capacity;
    }
    list->items[list->count++] = packet;
    return 0;
}

static void packet_list_free(PacketList *list) {
    for (size_t i = 0; i < list->count; ++i) av_packet_free(&list->items[i]);
    free(list->items);
    memset(list, 0, sizeof(*list));
}

static enum AVPixelFormat cuda_format(AVCodecContext *context,
                                      const enum AVPixelFormat *formats) {
    (void)context;
    for (; *formats != AV_PIX_FMT_NONE; ++formats)
        if (*formats == AV_PIX_FMT_CUDA) return *formats;
    return AV_PIX_FMT_NONE;
}

static int session_limit(void) {
    const char *value = getenv("FAST_VFX_SESSIONS");
    long sessions = DEFAULT_SESSIONS;
    if (value != NULL && *value != '\0') sessions = strtol(value, NULL, 10);
    if (sessions < 1) sessions = 1;
    if (sessions > MAX_SESSIONS) sessions = MAX_SESSIONS;
    return (int)sessions;
}

/* CUDA devices (each with its own stream) are created once per process and
 * reused across predictions: context setup is the dominant fixed cost of a
 * short clip. */
static pthread_mutex_t device_lock = PTHREAD_MUTEX_INITIALIZER;
static AVBufferRef *device_pool[MAX_SESSIONS];

static AVBufferRef *pooled_device(int index, char *error, size_t error_size) {
    AVBufferRef *ref = NULL;
    pthread_mutex_lock(&device_lock);
    if (device_pool[index] == NULL)
        (void)vfx_cuda_device_create(&device_pool[index], 0, error, error_size);
    if (device_pool[index] != NULL) ref = av_buffer_ref(device_pool[index]);
    pthread_mutex_unlock(&device_lock);
    return ref;
}

static void *warm_devices(void *argument) {
    int count = *(const int *)argument;
    char ignored[256];
    for (int i = 0; i < count; ++i) {
        AVBufferRef *ref = pooled_device(i, ignored, sizeof(ignored));
        av_buffer_unref(&ref);
    }
    return NULL;
}

/* --------------------------------------------------------------- worker */

static void job_fail(Job *job, const char *message) {
    pthread_mutex_lock(&job->lock);
    if (!job->abort) {
        job->abort = 1;
        (void)snprintf(job->error, sizeof(job->error), "%s", message);
    }
    pthread_cond_broadcast(&job->changed);
    pthread_mutex_unlock(&job->lock);
}

static int chunk_for_pts(const Job *job, int64_t pts) {
    int lo = 0, hi = job->chunk_count - 1;
    while (lo < hi) {
        int mid = lo + (hi - lo + 1) / 2;
        if (job->chunks[mid].start_pts <= pts) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/* Every packet for chunks before `chunk` has been produced by this worker. */
static void mark_done_before(Worker *w, int chunk) {
    Job *job = w->job;
    pthread_mutex_lock(&job->lock);
    for (int c = w->pending_chunk; c < chunk && c < job->chunk_count; ++c)
        if (job->chunks[c].owner == w->index) job->chunks[c].done = 1;
    if (chunk > w->pending_chunk) w->pending_chunk = chunk;
    pthread_cond_broadcast(&job->changed);
    pthread_mutex_unlock(&job->lock);
}

static int worker_drain_encoder(Worker *w) {
    Job *job = w->job;
    int status;
    int64_t clock = job->profile ? av_gettime_relative() : 0;
    while ((status = avcodec_receive_packet(w->encoder, w->encoded)) >= 0) {
        AVPacket *copy;
        int chunk;
        if (job->trace)
            fprintf(stderr, "[s%d] packet pts=%" PRId64 " dts=%" PRId64 " size=%d flags=%x\n",
                    w->index, w->encoded->pts, w->encoded->dts, w->encoded->size,
                    w->encoded->flags);
        if (w->encoded->duration <= 0)
            w->encoded->duration = av_rescale_q(1, av_inv_q(w->encoder->framerate),
                                                w->encoder->time_base);
        chunk = chunk_for_pts(job, w->encoded->pts);
        if (chunk > w->pending_chunk) mark_done_before(w, chunk);
        copy = av_packet_alloc();
        if (copy == NULL) return worker_fail(w, AVERROR(ENOMEM), "cannot buffer encoded video");
        av_packet_move_ref(copy, w->encoded);
        status = packet_list_push(&job->chunks[chunk].packets, copy);
        if (status < 0) {
            av_packet_free(&copy);
            return worker_fail(w, status, "cannot buffer encoded video");
        }
    }
    if (job->profile) w->time_encode_receive += av_gettime_relative() - clock;
    if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return 0;
    return worker_fail(w, status, "cannot receive encoded video");
}

static int worker_open_encoder(Worker *w) {
    Job *job = w->job;
    const AVCodecParameters *par = job->video_par;
    AVHWFramesContext *frame_context;
    AVDictionary *options = NULL;
    int status;
    w->frames = av_hwframe_ctx_alloc(w->device);
    if (w->frames == NULL) return worker_fail(w, AVERROR(ENOMEM), "cannot allocate CUDA surface pool");
    frame_context = (AVHWFramesContext *)w->frames->data;
    frame_context->format = AV_PIX_FMT_CUDA;
    frame_context->sw_format = AV_PIX_FMT_NV12;
    frame_context->width = par->width;
    frame_context->height = par->height;
    frame_context->initial_pool_size = 12;
    status = av_hwframe_ctx_init(w->frames);
    if (status < 0) return worker_fail(w, status, "cannot initialize CUDA surface pool");

    w->encoder = avcodec_alloc_context3(job->encoder_codec);
    if (w->encoder == NULL) return worker_fail(w, AVERROR(ENOMEM), "cannot allocate NVENC context");
    w->encoder->hw_frames_ctx = av_buffer_ref(w->frames);
    w->encoder->pix_fmt = AV_PIX_FMT_CUDA;
    w->encoder->width = par->width;
    w->encoder->height = par->height;
    w->encoder->sample_aspect_ratio = par->sample_aspect_ratio;
    w->encoder->color_range = par->color_range;
    w->encoder->colorspace = par->color_space;
    w->encoder->color_primaries = par->color_primaries;
    w->encoder->color_trc = par->color_trc;
    w->encoder->time_base = job->time_base;
    w->encoder->framerate = job->framerate;
    w->encoder->gop_size = (int)(2.0 * av_q2d(job->framerate) + 0.5);
    if (w->encoder->gop_size < 4) w->encoder->gop_size = 4;
    /* B-frames add reorder latency and can make very short clips begin with
     * negative DTS. Without them packets leave NVENC in pts order, which is
     * also what lets chunks be concatenated by timestamp. */
    w->encoder->max_b_frames = 0;
    if (job->global_header) w->encoder->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    av_dict_set(&options, "preset", "p7", 0);
    av_dict_set(&options, "tune", "hq", 0);
    av_dict_set(&options, "rc", "vbr", 0);
    av_dict_set(&options, "cq", "19", 0);
    av_dict_set(&options, "multipass", "qres", 0);
    av_dict_set(&options, "forced-idr", "1", 0);
    status = avcodec_open2(w->encoder, job->encoder_codec, &options);
    av_dict_free(&options);
    if (status < 0) return worker_fail(w, status, "cannot open %s", job->encoder_codec->name);
    return 0;
}

static int worker_open(Worker *w) {
    Job *job = w->job;
    int status;
    w->device = pooled_device(w->index, w->error, sizeof(w->error));
    if (w->device == NULL) return -1;
    w->packet = av_packet_alloc();
    w->encoded = av_packet_alloc();
    w->decoded = av_frame_alloc();
    w->work = av_frame_alloc();
    if (w->packet == NULL || w->encoded == NULL || w->decoded == NULL || w->work == NULL)
        return worker_fail(w, AVERROR(ENOMEM), "cannot allocate media buffers");
#define STAGE(name) if (job->profile) fprintf(stderr, "[s%d] %s at %.3fs\n", w->index, name, (double)(av_gettime_relative() - job->started) / 1e6)
    STAGE("device");
    status = avformat_open_input(&w->input, job->input_path, NULL, NULL);
    if (status < 0) return worker_fail(w, status, "cannot open input");
    STAGE("demuxer");
    if ((unsigned)job->video_in >= w->input->nb_streams)
        return worker_fail(w, 0, "input changed while opening");
    for (unsigned i = 0; i < w->input->nb_streams; ++i)
        w->input->streams[i]->discard = (int)i == job->video_in ? AVDISCARD_DEFAULT : AVDISCARD_ALL;

    w->decoder = avcodec_alloc_context3(job->decoder_codec);
    if (w->decoder == NULL) return worker_fail(w, AVERROR(ENOMEM), "cannot allocate decoder");
    status = avcodec_parameters_to_context(w->decoder, job->video_par);
    if (status < 0) return worker_fail(w, status, "cannot configure decoder");
    w->decoder->pkt_timebase = job->time_base;
    w->decoder->hw_device_ctx = av_buffer_ref(w->device);
    w->decoder->get_format = cuda_format;
    status = avcodec_open2(w->decoder, job->decoder_codec, NULL);
    if (status < 0) return worker_fail(w, status, "cannot open NVDEC decoder");
    STAGE("decoder");
    status = worker_open_encoder(w);
    STAGE("encoder");
    return status;
#undef STAGE
}

static int worker_process_frame(Worker *w, Chunk *chunk, AVFrame *frame, int64_t pts) {
    Job *job = w->job;
    AVHWFramesContext *source_frames;
    int status;
    if (frame->format != AV_PIX_FMT_CUDA || frame->hw_frames_ctx == NULL)
        return worker_fail(w, 0, "decoder did not return a CUDA frame");
    source_frames = (AVHWFramesContext *)frame->hw_frames_ctx->data;
    if (source_frames->sw_format != AV_PIX_FMT_NV12)
        return worker_fail(w, 0, "only 8-bit NV12 hardware surfaces are supported (decoder returned %s)",
                           av_get_pix_fmt_name(source_frames->sw_format));
    av_frame_unref(w->work);
    status = av_hwframe_get_buffer(w->frames, w->work, 0);
    if (status < 0) return worker_fail(w, status, "cannot allocate CUDA work surface");
    status = av_frame_copy_props(w->work, frame);
    if (status < 0) return worker_fail(w, status, "cannot copy frame timing");
    /* Some hardware decoders tag the final drained reference surface as
     * discard-only. It is still a display frame and must reach the output. */
    w->work->flags &= ~AV_FRAME_FLAG_DISCARD;
    w->work->pts = pts;
    /* The encoder owns its GOP structure; only chunk starts are forced to IDR
     * so each chunk is independently decodable after concatenation. */
    w->work->pict_type = w->force_key ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
    w->force_key = 0;
    if (job->trace)
        fprintf(stderr, "[s%d] frame pts=%" PRId64 " flags=%x\n", w->index, pts, frame->flags);
    if (vfx_cuda_copy_and_quantize_nv12(w->device, w->work, frame, job->levels,
                                        w->error, sizeof(w->error)) != 0)
        return -1;
    {
        int64_t clock = job->profile ? av_gettime_relative() : 0;
        status = avcodec_send_frame(w->encoder, w->work);
        if (job->profile) w->time_encode_send += av_gettime_relative() - clock;
    }
    if (status < 0) return worker_fail(w, status, "cannot submit frame to NVENC");
    ++chunk->frames;
    return worker_drain_encoder(w);
}

static int worker_process_chunk(Worker *w, int index) {
    Job *job = w->job;
    Chunk *chunk = &job->chunks[index];
    int finished = 0;
    int status;
    int64_t chunk_started = job->profile ? av_gettime_relative() : 0;
    if (w->decoder_used || index > 0) {
        /* Lands on the keyframe at seek_ts; frames before start_pts are
         * decoded as references only. */
        status = av_seek_frame(w->input, job->video_in, chunk->seek_ts, AVSEEK_FLAG_BACKWARD);
        if (status < 0) return worker_fail(w, status, "cannot seek to chunk %d", index);
        avcodec_flush_buffers(w->decoder);
    }
    w->decoder_used = 1;
    w->force_key = 1;
    while (!finished) {
        int64_t clock = job->profile ? av_gettime_relative() : 0;
        status = av_read_frame(w->input, w->packet);
        if (status == AVERROR_EOF) {
            status = avcodec_send_packet(w->decoder, NULL);
            if (status < 0 && status != AVERROR_EOF)
                return worker_fail(w, status, "cannot flush NVDEC");
        } else if (status < 0) {
            return worker_fail(w, status, "cannot read input");
        } else {
            if (w->packet->stream_index != job->video_in) {
                av_packet_unref(w->packet);
                continue;
            }
            status = avcodec_send_packet(w->decoder, w->packet);
            av_packet_unref(w->packet);
            if (status < 0) return worker_fail(w, status, "cannot submit packet to NVDEC");
        }
        /* Decoders emit frames in display order, so the first frame at or past
         * the next chunk's start proves this chunk is complete. Frames before
         * the start (open-GOP leading pictures) belong to the previous chunk,
         * whose decoder has their references. */
        if (job->profile) w->time_decode += av_gettime_relative() - clock;
        for (;;) {
            int64_t pts;
            clock = job->profile ? av_gettime_relative() : 0;
            status = avcodec_receive_frame(w->decoder, w->decoded);
            if (job->profile) w->time_decode += av_gettime_relative() - clock;
            if (status < 0) break;
            pts = w->decoded->best_effort_timestamp != AV_NOPTS_VALUE
                              ? w->decoded->best_effort_timestamp : w->decoded->pts;
            if (job->chunk_count > 1 && pts == AV_NOPTS_VALUE) {
                av_frame_unref(w->decoded);
                return worker_fail(w, 0, "decoded frame has no timestamp");
            }
            if (pts != AV_NOPTS_VALUE && pts < chunk->start_pts) {
                av_frame_unref(w->decoded);
                continue;
            }
            if (pts != AV_NOPTS_VALUE && pts >= chunk->end_pts) {
                av_frame_unref(w->decoded);
                finished = 1;
                break;
            }
            status = worker_process_frame(w, chunk, w->decoded, pts);
            av_frame_unref(w->decoded);
            if (status != 0) return -1;
        }
        if (status == AVERROR_EOF) finished = 1;
        else if (!finished && status != AVERROR(EAGAIN))
            return worker_fail(w, status, "cannot receive NVDEC frame");
    }
    if (job->profile)
        fprintf(stderr, "[s%d] chunk %d: %lu frames, %.3f-%.3fs\n", w->index, index, chunk->frames,
                (double)(chunk_started - job->started) / 1e6,
                (double)(av_gettime_relative() - job->started) / 1e6);
    return 0;
}

static int worker_run(Worker *w) {
    Job *job = w->job;
    int status;
    for (;;) {
        int index = -1;
        pthread_mutex_lock(&job->lock);
        if (!job->abort && job->next_chunk < job->chunk_count) {
            index = job->next_chunk++;
            job->chunks[index].owner = w->index;
        }
        pthread_mutex_unlock(&job->lock);
        if (index < 0) break;
        if (job->trace) fprintf(stderr, "[s%d] chunk %d\n", w->index, index);
        if (worker_process_chunk(w, index) != 0) return -1;
    }
    status = avcodec_send_frame(w->encoder, NULL);
    if (status < 0) return worker_fail(w, status, "cannot flush NVENC");
    if (worker_drain_encoder(w) != 0) return -1;
    if (vfx_cuda_device_sync(w->device, w->error, sizeof(w->error)) != 0) return -1;
    mark_done_before(w, INT_MAX);
    if (job->profile)
        fprintf(stderr, "[s%d] done at %.3fs: decode %.3fs, encode send %.3fs, encode receive %.3fs\n",
                w->index, (double)(av_gettime_relative() - job->started) / 1e6,
                (double)w->time_decode / 1e6, (double)w->time_encode_send / 1e6,
                (double)w->time_encode_receive / 1e6);
    return 0;
}

static int same_extradata(const AVCodecContext *a, const AVCodecContext *b) {
    return a->extradata_size == b->extradata_size &&
           (a->extradata_size == 0 || memcmp(a->extradata, b->extradata, (size_t)a->extradata_size) == 0);
}

static void *worker_main(void *argument) {
    Worker *w = argument;
    Job *job = w->job;
    int ready = worker_open(w) == 0;
    int run;
    /* Sessions start as soon as they open: NVENC initialization is
     * serialized inside libavcodec, so waiting for every session would idle
     * the first ones. Chunks are concatenated into one stream, so a session
     * whose sequence header differs from the first session's sits out. */
    pthread_mutex_lock(&job->lock);
    if (ready) {
        if (job->lead == NULL) {
            job->lead = w;
        } else if (!same_extradata(job->lead->encoder, w->encoder)) {
            ready = 0;
            (void)snprintf(w->error, sizeof(w->error), "NVENC sequence headers differ between sessions");
        }
    }
    w->state = ready ? 1 : -1;
    if (ready) ++job->ready_count;
    ++job->opened;
    pthread_cond_broadcast(&job->changed);
    run = ready && !job->abort;
    pthread_mutex_unlock(&job->lock);
    if (run && worker_run(w) != 0) job_fail(job, w->error);
    return NULL;
}

static void worker_free(Worker *w) {
    av_frame_free(&w->work);
    av_frame_free(&w->decoded);
    av_packet_free(&w->encoded);
    av_packet_free(&w->packet);
    avcodec_free_context(&w->encoder);
    avcodec_free_context(&w->decoder);
    av_buffer_unref(&w->frames);
    av_buffer_unref(&w->device);
    if (w->input != NULL) avformat_close_input(&w->input);
}

/* ------------------------------------------------------------- planning */

static int single_chunk(Job *job) {
    job->chunks = calloc(1, sizeof(*job->chunks));
    if (job->chunks == NULL) return AVERROR(ENOMEM);
    job->chunks[0].start_pts = INT64_MIN;
    job->chunks[0].end_pts = INT64_MAX;
    job->chunks[0].owner = -1;
    job->chunk_count = 1;
    job->session_count = 1;
    return 0;
}

/* Seek exactly as a worker will and report the display timestamp of the
 * keyframe the demuxer lands on, or AV_NOPTS_VALUE. */
static int64_t probe_seek(AVFormatContext *input, int stream_index, int64_t seek_ts,
                          AVPacket *packet) {
    int status;
    int64_t pts = AV_NOPTS_VALUE;
    if (av_seek_frame(input, stream_index, seek_ts, AVSEEK_FLAG_BACKWARD) < 0) return AV_NOPTS_VALUE;
    while ((status = av_read_frame(input, packet)) >= 0 && packet->stream_index != stream_index)
        av_packet_unref(packet);
    if (status >= 0 && (packet->flags & AV_PKT_FLAG_KEY)) pts = packet->pts;
    av_packet_unref(packet);
    return pts;
}

static int chunks_per_session(void) {
    const char *value = getenv("FAST_VFX_CHUNKS_PER_SESSION");
    long count = 1;
    if (value != NULL && *value != '\0') count = strtol(value, NULL, 10);
    return count < 1 ? 1 : count > 64 ? 64 : (int)count;
}

/* Split the video into chunks of roughly equal duration. A chunk may start
 * anywhere: its worker seeks to a keyframe whose display time is not after
 * the chunk start and decodes (but does not encode) the frames in between.
 * The seek timestamp is found by probing, so it does not matter whether the
 * demuxer seeks by decode or display time. A boundary moves onto the landing
 * keyframe when that is close, which skips the warm-up. Any doubt about the
 * input (no index, not seekable, missing timestamps) falls back to one
 * sequential chunk. */
static int plan_chunks(Job *job, AVFormatContext *input, int sessions) {
    AVStream *stream = input->streams[job->video_in];
    int entries = avformat_index_get_entries_count(stream);
    int wanted, count = 1;
    int64_t first = INT64_MAX, last = INT64_MIN, length, snap;
    double seconds, chunk_seconds;
    Chunk *chunks = NULL;
    AVPacket *packet = NULL;
    int status = 0;

    if (sessions <= 1 || input->pb == NULL || !(input->pb->seekable & AVIO_SEEKABLE_NORMAL) ||
        entries < 2)
        return single_chunk(job);
    for (int i = 0; i < entries; ++i) {
        const AVIndexEntry *entry = avformat_index_get_entry(stream, i);
        if (entry == NULL || (entry->flags & AVINDEX_DISCARD_FRAME)) continue;
        if (entry->timestamp < first) first = entry->timestamp;
        if (entry->timestamp > last) last = entry->timestamp;
    }
    if (last <= first) return single_chunk(job);
    seconds = (double)(last - first) * av_q2d(stream->time_base);
    {
        /* Opening an NVENC session takes ~0.1-0.25 s and libavcodec
         * serializes it, so only add sessions the work can pay back. One p7
         * session encodes roughly 600 Mpixel/s on current GPUs. */
        int64_t frames = stream->nb_frames > 0 ? stream->nb_frames : entries;
        double single_session = (double)frames * (double)job->video_par->width *
                                (double)job->video_par->height / 600e6;
        int useful = (int)(single_session / SESSION_PAYBACK_SECONDS);
        /* An explicit FAST_VFX_SESSIONS is honoured as given. */
        if (useful < sessions && getenv("FAST_VFX_SESSIONS") == NULL) sessions = useful;
        if (job->trace)
            fprintf(stderr, "estimated single-session encode %.2fs -> %d sessions\n",
                    single_session, sessions < 1 ? 1 : sessions);
        if (sessions <= 1) return single_chunk(job);
    }
    /* One chunk per session measured fastest: finer chunks balance sessions
     * better but each one costs a warm-up decode from the previous keyframe.
     * Chunks shorter than ~2 s never pay off. */
    chunk_seconds = seconds / (double)(sessions * chunks_per_session());
    if (chunk_seconds < 2.0) chunk_seconds = 2.0;
    if (chunk_seconds > MAX_CHUNK_SECONDS) chunk_seconds = MAX_CHUNK_SECONDS;
    wanted = (int)(seconds / chunk_seconds + 0.5);
    if (wanted <= 1) return single_chunk(job);

    chunks = calloc((size_t)wanted, sizeof(*chunks));
    packet = av_packet_alloc();
    if (chunks == NULL || packet == NULL) {
        status = AVERROR(ENOMEM);
        goto done;
    }
    length = (last - first) / wanted;
    snap = length / 4;
    chunks[0].start_pts = INT64_MIN;
    for (int k = 1; k < wanted; ++k) {
        int64_t target = first + length * k;
        int64_t seek_ts = target, landed = AV_NOPTS_VALUE;
        for (int attempt = 0; attempt < 8; ++attempt) {
            landed = probe_seek(input, job->video_in, seek_ts, packet);
            if (landed == AV_NOPTS_VALUE || landed <= target) break;
            seek_ts -= (landed - target) + length / 8 + 1;
        }
        if (landed == AV_NOPTS_VALUE) goto sequential;
        if (landed > target) continue;
        if (target - landed <= snap) target = landed;
        if (target <= chunks[count - 1].start_pts) continue;
        chunks[count].seek_ts = seek_ts;
        chunks[count].start_pts = target;
        ++count;
    }
    if (count <= 1) goto sequential;
    for (int c = 0; c < count; ++c) {
        chunks[c].end_pts = c + 1 < count ? chunks[c + 1].start_pts : INT64_MAX;
        chunks[c].owner = -1;
        if (job->trace)
            fprintf(stderr, "chunk %d: seek %" PRId64 " start %" PRId64 "\n", c,
                    chunks[c].seek_ts, chunks[c].start_pts);
    }
    job->chunks = chunks;
    job->chunk_count = count;
    job->session_count = sessions < count ? sessions : count;
    chunks = NULL;
    goto done;

sequential:
    status = single_chunk(job);
done:
    av_packet_free(&packet);
    free(chunks);
    return status;
}

/* --------------------------------------------------------------- output */

static int write_audio_until(Pipeline *p, const AVPacket *video, AVRational video_tb) {
    int status;
    if (p->audio == NULL) return 0;
    while (!p->audio_done) {
        AVPacket *packet = p->audio_packet;
        AVStream *in_stream, *out_stream;
        int64_t ts;
        if (!p->audio_pending) {
            status = av_read_frame(p->audio, packet);
            if (status == AVERROR_EOF) {
                p->audio_done = 1;
                break;
            }
            if (status < 0) return fail(p, status, "cannot read audio");
            if (packet->stream_index < 0 || (unsigned)packet->stream_index >= p->audio->nb_streams ||
                p->stream_map[packet->stream_index] < 0 ||
                packet->stream_index == p->job.video_in) {
                av_packet_unref(packet);
                continue;
            }
            p->audio_pending = 1;
        }
        in_stream = p->audio->streams[packet->stream_index];
        ts = packet->dts != AV_NOPTS_VALUE ? packet->dts : packet->pts;
        if (video != NULL && ts != AV_NOPTS_VALUE &&
            av_compare_ts(ts, in_stream->time_base, video->dts, video_tb) > 0)
            break;
        out_stream = p->output->streams[p->stream_map[packet->stream_index]];
        av_packet_rescale_ts(packet, in_stream->time_base, out_stream->time_base);
        packet->stream_index = out_stream->index;
        packet->pos = -1;
        p->audio_pending = 0;
        status = av_interleaved_write_frame(p->output, packet);
        av_packet_unref(packet);
        if (status < 0) return fail(p, status, "cannot remux audio");
    }
    return 0;
}

static int configure_output(Pipeline *p, const char *path) {
    int status;
    status = avformat_alloc_output_context2(&p->output, NULL, "mp4", path);
    if (status < 0 || p->output == NULL) return fail(p, status, "cannot create MP4 output");
    p->job.global_header = (p->output->oformat->flags & AVFMT_GLOBALHEADER) != 0;
    p->stream_map = malloc(sizeof(*p->stream_map) * p->input->nb_streams);
    if (p->stream_map == NULL) return fail(p, AVERROR(ENOMEM), "cannot allocate stream map");
    for (unsigned i = 0; i < p->input->nb_streams; ++i) p->stream_map[i] = -1;
    return 0;
}

static int write_header(Pipeline *p, const char *path, const AVCodecContext *encoder) {
    AVStream *output_video;
    AVDictionary *options = NULL;
    int status, audio_streams = 0;
    output_video = avformat_new_stream(p->output, NULL);
    if (output_video == NULL) return fail(p, AVERROR(ENOMEM), "cannot create output video stream");
    p->video_out = output_video->index;
    p->stream_map[p->job.video_in] = p->video_out;
    output_video->time_base = encoder->time_base;
    status = avcodec_parameters_from_context(output_video->codecpar, encoder);
    if (status < 0) return fail(p, status, "cannot publish encoder parameters");

    /* Losslessly remux compatible audio. Unsupported tracks are deliberately
     * omitted rather than triggering a hidden CPU transcode. */
    for (unsigned i = 0; i < p->input->nb_streams; ++i) {
        AVStream *in_stream = p->input->streams[i];
        AVStream *out_stream;
        if ((int)i == p->job.video_in || in_stream->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) continue;
        if (avformat_query_codec(p->output->oformat, in_stream->codecpar->codec_id,
                                 FF_COMPLIANCE_NORMAL) <= 0) continue;
        out_stream = avformat_new_stream(p->output, NULL);
        if (out_stream == NULL) return fail(p, AVERROR(ENOMEM), "cannot create audio stream");
        status = avcodec_parameters_copy(out_stream->codecpar, in_stream->codecpar);
        if (status < 0) return fail(p, status, "cannot copy audio stream");
        out_stream->codecpar->codec_tag = 0;
        out_stream->time_base = in_stream->time_base;
        p->stream_map[i] = out_stream->index;
        ++audio_streams;
    }
    if (audio_streams > 0) {
        status = avformat_open_input(&p->audio, p->job.input_path, NULL, NULL);
        if (status < 0) return fail(p, status, "cannot open input for audio");
        for (unsigned i = 0; i < p->audio->nb_streams; ++i)
            if (i >= p->input->nb_streams || p->stream_map[i] < 0 || (int)i == p->job.video_in)
                p->audio->streams[i]->discard = AVDISCARD_ALL;
        p->audio_packet = av_packet_alloc();
        if (p->audio_packet == NULL) return fail(p, AVERROR(ENOMEM), "cannot allocate audio packet");
    }
    if (!(p->output->oformat->flags & AVFMT_NOFILE)) {
        status = avio_open(&p->output->pb, path, AVIO_FLAG_WRITE);
        if (status < 0) return fail(p, status, "cannot open output file");
    }
    av_dict_set(&options, "movflags", "+faststart", 0);
    status = avformat_write_header(p->output, &options);
    av_dict_free(&options);
    if (status < 0) return fail(p, status, "cannot write MP4 header");
    return 0;
}

static int write_chunk(Pipeline *p, Chunk *chunk, AVRational encoder_tb) {
    AVStream *stream = p->output->streams[p->video_out];
    for (size_t i = 0; i < chunk->packets.count; ++i) {
        AVPacket *packet = chunk->packets.items[i];
        int status;
        if (write_audio_until(p, packet, encoder_tb) != 0) return -1;
        av_packet_rescale_ts(packet, encoder_tb, stream->time_base);
        packet->stream_index = p->video_out;
        status = av_interleaved_write_frame(p->output, packet);
        if (status < 0) return fail(p, status, "cannot mux encoded video");
    }
    packet_list_free(&chunk->packets);
    return 0;
}

static void pipeline_free(Pipeline *p) {
    Job *job = &p->job;
    for (int i = 0; i < job->worker_count; ++i) worker_free(&job->workers[i]);
    for (int c = 0; c < job->chunk_count; ++c) packet_list_free(&job->chunks[c].packets);
    free(job->chunks);
    av_packet_free(&p->audio_packet);
    if (p->audio != NULL) avformat_close_input(&p->audio);
    if (p->input != NULL) avformat_close_input(&p->input);
    if (p->output != NULL) {
        if (!(p->output->oformat->flags & AVFMT_NOFILE)) avio_closep(&p->output->pb);
        avformat_free_context(p->output);
    }
    free(p->stream_map);
}

/* Start workers, wait for their sessions, publish the header and mux chunks
 * in order as they complete. */
static int run_job(Pipeline *p, const char *output_path, vfx_metrics *metrics) {
    Job *job = &p->job;
    Worker *lead;
    unsigned long frames = 0;
    int result = -1;
    job->worker_count = job->session_count;
    for (int i = 0; i < job->worker_count; ++i) {
        Worker *w = &job->workers[i];
        w->job = job;
        w->index = i;
        if (pthread_create(&w->thread, NULL, worker_main, w) != 0) {
            w->state = -1;
            (void)snprintf(w->error, sizeof(w->error), "cannot start worker thread");
            continue;
        }
        w->thread_started = 1;
    }

    pthread_mutex_lock(&job->lock);
    while (job->lead == NULL && job->opened < job->worker_count)
        pthread_cond_wait(&job->changed, &job->lock);
    lead = job->lead;
    pthread_mutex_unlock(&job->lock);
    if (lead == NULL) {
        for (int i = 0; i < job->worker_count; ++i)
            if (job->workers[i].error[0] != '\0') {
                fail(p, 0, "%s", job->workers[i].error);
                break;
            }
        if (p->error[0] == '\0') fail(p, 0, "no NVDEC/NVENC session could be opened");
        goto stop;
    }
    if (job->trace || job->profile)
        fprintf(stderr, "first session ready at %.3fs, chunks: %d\n",
                (double)(av_gettime_relative() - job->started) / 1e6, job->chunk_count);
    if (write_header(p, output_path, lead->encoder) != 0) goto stop;

    for (int c = 0; c < job->chunk_count; ++c) {
        Chunk *chunk = &job->chunks[c];
        pthread_mutex_lock(&job->lock);
        while (!chunk->done && !job->abort) pthread_cond_wait(&job->changed, &job->lock);
        if (job->abort) {
            pthread_mutex_unlock(&job->lock);
            fail(p, 0, "%s", job->error);
            goto stop;
        }
        pthread_mutex_unlock(&job->lock);
        if (write_chunk(p, chunk, lead->encoder->time_base) != 0) goto stop;
        frames += chunk->frames;
    }
    if (write_audio_until(p, NULL, lead->encoder->time_base) != 0) goto stop;
    {
        int status = av_write_trailer(p->output);
        if (status < 0) {
            fail(p, status, "cannot finish output");
            goto stop;
        }
    }
    if (metrics != NULL) {
        metrics->frames = frames;
        metrics->width = job->video_par->width;
        metrics->height = job->video_par->height;
        metrics->chunks = job->chunk_count;
    }
    result = 0;

stop:
    pthread_mutex_lock(&job->lock);
    if (result != 0) job->abort = 1;
    pthread_cond_broadcast(&job->changed);
    pthread_mutex_unlock(&job->lock);
    for (int i = 0; i < job->worker_count; ++i)
        if (job->workers[i].thread_started) pthread_join(job->workers[i].thread, NULL);
    if (metrics != NULL) metrics->sessions = job->ready_count;
    return result;
}

int vfx_process_video(const char *input, const char *output,
                      int levels, const char *encoder,
                      vfx_metrics *metrics, char *error, size_t error_size) {
    Pipeline p;
    Job *job = &p.job;
    const AVCodec *decoder_codec = NULL;
    AVStream *video;
    int status = 0, result = -1;
    int warming = 0, warm_sessions = 0;
    pthread_t warmer;
    int64_t started = av_gettime_relative();
    memset(&p, 0, sizeof(p));
    p.error = error;
    p.error_size = error_size;
    p.video_out = -1;
    job->video_in = -1;
    job->trace = getenv("FAST_VFX_TRACE") != NULL;
    job->profile = getenv("FAST_VFX_PROFILE") != NULL;
    job->started = started;
    pthread_mutex_init(&job->lock, NULL);
    pthread_cond_init(&job->changed, NULL);
    if (error_size != 0) error[0] = '\0';
    if (input == NULL || output == NULL || encoder == NULL || levels < 2 || levels > 256 ||
        (strcmp(encoder, "av1_nvenc") != 0 && strcmp(encoder, "h264_nvenc") != 0)) {
        fail(&p, 0, "invalid input, levels, or encoder");
        goto done;
    }
    job->input_path = input;
    job->levels = levels;
    job->encoder_codec = avcodec_find_encoder_by_name(encoder);
    if (job->encoder_codec == NULL) {
        fail(&p, 0, "NVENC encoder '%s' is unavailable", encoder);
        goto done;
    }
    av_log_set_level(AV_LOG_WARNING);
    avformat_network_init();
    /* CUDA initialization overlaps probing; workers wait on the pool lock. */
    warm_sessions = session_limit();
    if (warm_sessions > 2) warm_sessions = 2; /* the rest are created on demand */
    warming = pthread_create(&warmer, NULL, warm_devices, &warm_sessions) == 0;
    status = avformat_open_input(&p.input, input, NULL, NULL);
    if (status < 0) { fail(&p, status, "cannot open input"); goto done; }
    status = avformat_find_stream_info(p.input, NULL);
    if (status < 0) { fail(&p, status, "cannot inspect input"); goto done; }
    if (job->profile) fprintf(stderr, "probed at %.3fs\n", (double)(av_gettime_relative() - started) / 1e6);
    job->video_in = av_find_best_stream(p.input, AVMEDIA_TYPE_VIDEO, -1, -1, &decoder_codec, 0);
    if (job->video_in < 0) { fail(&p, job->video_in, "input has no video stream"); goto done; }
    video = p.input->streams[job->video_in];
    job->decoder_codec = decoder_codec;
    job->video_par = video->codecpar;
    job->time_base = video->time_base;
    job->framerate = av_guess_frame_rate(p.input, video, NULL);
    if (job->framerate.num <= 0 || job->framerate.den <= 0) job->framerate = (AVRational){30, 1};
    if (configure_output(&p, output) != 0) goto done;
    status = plan_chunks(job, p.input, session_limit());
    if (status < 0) { fail(&p, status, "cannot plan chunks"); goto done; }
    if (job->profile) fprintf(stderr, "planned at %.3fs\n", (double)(av_gettime_relative() - started) / 1e6);
    if (run_job(&p, output, metrics) != 0) goto done;
    result = 0;
    if (metrics != NULL)
        metrics->seconds = (double)(av_gettime_relative() - started) / 1000000.0;

done:
    if (warming) pthread_join(warmer, NULL);
    pipeline_free(&p);
    pthread_cond_destroy(&job->changed);
    pthread_mutex_destroy(&job->lock);
    return result;
}

int vfx_fetch_to_file(const char *url, const char *path, char *error, size_t error_size) {
    AVIOContext *in = NULL;
    FILE *out;
    unsigned char *buffer;
    int status, result = -1;
    avformat_network_init();
    status = avio_open2(&in, url, AVIO_FLAG_READ, NULL, NULL);
    if (status < 0) {
        char detail[AV_ERROR_MAX_STRING_SIZE] = {0};
        av_strerror(status, detail, sizeof(detail));
        (void)snprintf(error, error_size, "cannot open input URL: %s", detail);
        return -1;
    }
    out = fopen(path, "wb");
    buffer = malloc(1u << 20);
    if (out == NULL || buffer == NULL) {
        (void)snprintf(error, error_size, "cannot create local input copy: %s", strerror(errno));
        goto done;
    }
    for (;;) {
        int got = avio_read(in, buffer, 1 << 20);
        if (got == AVERROR_EOF || got == 0) break;
        if (got < 0) {
            (void)snprintf(error, error_size, "cannot download input");
            goto done;
        }
        if (fwrite(buffer, 1, (size_t)got, out) != (size_t)got) {
            (void)snprintf(error, error_size, "cannot write local input copy: %s", strerror(errno));
            goto done;
        }
    }
    result = 0;
done:
    if (out != NULL && fclose(out) != 0 && result == 0) {
        (void)snprintf(error, error_size, "cannot write local input copy: %s", strerror(errno));
        result = -1;
    }
    free(buffer);
    avio_closep(&in);
    return result;
}
