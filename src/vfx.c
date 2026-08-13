#define _POSIX_C_SOURCE 200809L

#include "vfx.h"
#include "vfx_cuda.h"

#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libavutil/time.h>

#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    AVFormatContext *input;
    AVFormatContext *output;
    AVCodecContext *decoder;
    AVCodecContext *encoder;
    AVBufferRef *device;
    AVBufferRef *frames;
    AVPacket *packet;
    AVPacket *encoded;
    AVFrame *decoded;
    AVFrame *work;
    int video_in;
    int video_out;
    int *stream_map;
    unsigned long frame_count;
    int trace;
    char *error;
    size_t error_size;
} Pipeline;

static enum AVPixelFormat cuda_format(AVCodecContext *context,
                                      const enum AVPixelFormat *formats) {
    (void)context;
    for (; *formats != AV_PIX_FMT_NONE; ++formats)
        if (*formats == AV_PIX_FMT_CUDA) return *formats;
    return AV_PIX_FMT_NONE;
}

static int fail(Pipeline *p, int code, const char *format, ...) {
    va_list args;
    char detail[AV_ERROR_MAX_STRING_SIZE] = {0};
    size_t used;
    va_start(args, format);
    (void)vsnprintf(p->error, p->error_size, format, args);
    va_end(args);
    used = strlen(p->error);
    if (code < 0 && used + 3 < p->error_size) {
        av_strerror(code, detail, sizeof(detail));
        (void)snprintf(p->error + used, p->error_size - used, ": %s", detail);
    }
    return -1;
}

static void pipeline_free(Pipeline *p) {
    av_frame_free(&p->work);
    av_frame_free(&p->decoded);
    av_packet_free(&p->encoded);
    av_packet_free(&p->packet);
    avcodec_free_context(&p->encoder);
    avcodec_free_context(&p->decoder);
    av_buffer_unref(&p->frames);
    av_buffer_unref(&p->device);
    if (p->input != NULL) avformat_close_input(&p->input);
    if (p->output != NULL) {
        if (!(p->output->oformat->flags & AVFMT_NOFILE)) avio_closep(&p->output->pb);
        avformat_free_context(p->output);
    }
    free(p->stream_map);
}

static int drain_encoder(Pipeline *p) {
    int status;
    AVStream *stream = p->output->streams[p->video_out];
    while ((status = avcodec_receive_packet(p->encoder, p->encoded)) >= 0) {
        if (p->trace)
            fprintf(stderr, "encode packet pts=%" PRId64 " dts=%" PRId64 " duration=%" PRId64 " size=%d flags=%x\n",
                    p->encoded->pts, p->encoded->dts, p->encoded->duration,
                    p->encoded->size, p->encoded->flags);
        if (p->encoded->duration <= 0)
            p->encoded->duration = av_rescale_q(1, av_inv_q(p->encoder->framerate),
                                                p->encoder->time_base);
        av_packet_rescale_ts(p->encoded, p->encoder->time_base, stream->time_base);
        p->encoded->stream_index = p->video_out;
        status = av_interleaved_write_frame(p->output, p->encoded);
        av_packet_unref(p->encoded);
        if (status < 0) return fail(p, status, "cannot mux encoded video");
    }
    if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return 0;
    return fail(p, status, "cannot receive encoded video");
}

static int process_decoded_frame_levels(Pipeline *p, AVFrame *frame, int levels) {
    AVHWFramesContext *source_frames;
    int status;
    if (frame->format != AV_PIX_FMT_CUDA || frame->hw_frames_ctx == NULL)
        return fail(p, 0, "decoder did not return a CUDA frame");
    source_frames = (AVHWFramesContext *)frame->hw_frames_ctx->data;
    if (source_frames->sw_format != AV_PIX_FMT_NV12)
        return fail(p, 0, "only 8-bit NV12 hardware surfaces are supported (decoder returned %s)",
                    av_get_pix_fmt_name(source_frames->sw_format));
    av_frame_unref(p->work);
    status = av_hwframe_get_buffer(p->frames, p->work, 0);
    if (status < 0) return fail(p, status, "cannot allocate CUDA work surface");
    status = av_frame_copy_props(p->work, frame);
    if (status < 0) return fail(p, status, "cannot copy frame timing");
    /* Some hardware decoders tag the final drained reference surface as
     * discard-only. It is still a display frame and must reach the output. */
    p->work->flags &= ~AV_FRAME_FLAG_DISCARD;
    p->work->pts = frame->best_effort_timestamp != AV_NOPTS_VALUE
                      ? frame->best_effort_timestamp : frame->pts;
    if (p->trace)
        fprintf(stderr, "decode frame pts=%" PRId64 " best=%" PRId64 " flags=%x\n",
                frame->pts, frame->best_effort_timestamp, frame->flags);
    if (vfx_cuda_copy_and_quantize_nv12(p->device, p->work, frame, levels,
                                        p->error, p->error_size) != 0)
        return -1;
    status = avcodec_send_frame(p->encoder, p->work);
    if (status < 0) return fail(p, status, "cannot submit frame to NVENC");
    ++p->frame_count;
    return drain_encoder(p);
}

static int drain_decoder(Pipeline *p, int levels) {
    int status;
    while ((status = avcodec_receive_frame(p->decoder, p->decoded)) >= 0) {
        if (process_decoded_frame_levels(p, p->decoded, levels) != 0) return -1;
        av_frame_unref(p->decoded);
    }
    if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return 0;
    return fail(p, status, "cannot receive NVDEC frame");
}

static int configure_output(Pipeline *p, const char *path, const char *encoder_name) {
    const AVCodec *codec = avcodec_find_encoder_by_name(encoder_name);
    AVHWFramesContext *frame_context;
    AVStream *input_video = p->input->streams[p->video_in];
    AVStream *output_video;
    AVDictionary *options = NULL;
    int status;
    if (codec == NULL) return fail(p, 0, "NVENC encoder '%s' is unavailable", encoder_name);
    status = avformat_alloc_output_context2(&p->output, NULL, "mp4", path);
    if (status < 0 || p->output == NULL) return fail(p, status, "cannot create MP4 output");
    p->stream_map = malloc(sizeof(*p->stream_map) * p->input->nb_streams);
    if (p->stream_map == NULL) return fail(p, AVERROR(ENOMEM), "cannot allocate stream map");
    for (unsigned i = 0; i < p->input->nb_streams; ++i) p->stream_map[i] = -1;

    p->encoder = avcodec_alloc_context3(codec);
    if (p->encoder == NULL) return fail(p, AVERROR(ENOMEM), "cannot allocate NVENC context");
    p->frames = av_hwframe_ctx_alloc(p->device);
    if (p->frames == NULL) return fail(p, AVERROR(ENOMEM), "cannot allocate CUDA surface pool");
    frame_context = (AVHWFramesContext *)p->frames->data;
    frame_context->format = AV_PIX_FMT_CUDA;
    frame_context->sw_format = AV_PIX_FMT_NV12;
    frame_context->width = p->decoder->width;
    frame_context->height = p->decoder->height;
    frame_context->initial_pool_size = 12;
    status = av_hwframe_ctx_init(p->frames);
    if (status < 0) return fail(p, status, "cannot initialize CUDA surface pool");

    p->encoder->hw_frames_ctx = av_buffer_ref(p->frames);
    p->encoder->pix_fmt = AV_PIX_FMT_CUDA;
    p->encoder->width = p->decoder->width;
    p->encoder->height = p->decoder->height;
    p->encoder->sample_aspect_ratio = p->decoder->sample_aspect_ratio;
    p->encoder->color_range = p->decoder->color_range;
    p->encoder->colorspace = p->decoder->colorspace;
    p->encoder->color_primaries = p->decoder->color_primaries;
    p->encoder->color_trc = p->decoder->color_trc;
    p->encoder->time_base = input_video->time_base;
    p->encoder->framerate = av_guess_frame_rate(p->input, input_video, NULL);
    if (p->encoder->framerate.num <= 0 || p->encoder->framerate.den <= 0)
        p->encoder->framerate = (AVRational){30, 1};
    p->encoder->gop_size = (int)(2.0 * av_q2d(p->encoder->framerate) + 0.5);
    if (p->encoder->gop_size < 4) p->encoder->gop_size = 4;
    /* B-frames add reorder latency and can make very short clips begin with
     * negative DTS. The service optimizes for predictable low-overhead jobs. */
    p->encoder->max_b_frames = 0;
    if (p->output->oformat->flags & AVFMT_GLOBALHEADER)
        p->encoder->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    av_dict_set(&options, "preset", "p7", 0);
    av_dict_set(&options, "tune", "hq", 0);
    av_dict_set(&options, "rc", "vbr", 0);
    av_dict_set(&options, "cq", "19", 0);
    av_dict_set(&options, "multipass", "qres", 0);
    status = avcodec_open2(p->encoder, codec, &options);
    av_dict_free(&options);
    if (status < 0) return fail(p, status, "cannot open %s", encoder_name);

    output_video = avformat_new_stream(p->output, NULL);
    if (output_video == NULL) return fail(p, AVERROR(ENOMEM), "cannot create output video stream");
    p->video_out = output_video->index;
    p->stream_map[p->video_in] = p->video_out;
    output_video->time_base = p->encoder->time_base;
    status = avcodec_parameters_from_context(output_video->codecpar, p->encoder);
    if (status < 0) return fail(p, status, "cannot publish encoder parameters");

    /* Losslessly remux compatible audio. Unsupported tracks are deliberately
     * omitted rather than triggering a hidden CPU transcode. */
    for (unsigned i = 0; i < p->input->nb_streams; ++i) {
        AVStream *in_stream = p->input->streams[i];
        AVStream *out_stream;
        if ((int)i == p->video_in || in_stream->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) continue;
        if (avformat_query_codec(p->output->oformat, in_stream->codecpar->codec_id,
                                 FF_COMPLIANCE_NORMAL) <= 0) continue;
        out_stream = avformat_new_stream(p->output, NULL);
        if (out_stream == NULL) return fail(p, AVERROR(ENOMEM), "cannot create audio stream");
        status = avcodec_parameters_copy(out_stream->codecpar, in_stream->codecpar);
        if (status < 0) return fail(p, status, "cannot copy audio stream");
        out_stream->codecpar->codec_tag = 0;
        out_stream->time_base = in_stream->time_base;
        p->stream_map[i] = out_stream->index;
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

int vfx_process_video(const char *input, const char *output,
                      int levels, const char *encoder,
                      vfx_metrics *metrics, char *error, size_t error_size) {
    Pipeline p;
    const AVCodec *decoder_codec;
    AVDictionary *device_options = NULL;
    int status = 0;
    int64_t started = av_gettime_relative();
    memset(&p, 0, sizeof(p));
    p.video_in = -1;
    p.video_out = -1;
    p.error = error;
    p.error_size = error_size;
    p.trace = getenv("FAST_VFX_TRACE") != NULL;
    if (error_size != 0) error[0] = '\0';
    if (input == NULL || output == NULL || levels < 2 || levels > 256 ||
        (strcmp(encoder, "av1_nvenc") != 0 && strcmp(encoder, "h264_nvenc") != 0)) {
        return fail(&p, 0, "invalid input, levels, or encoder");
    }
    av_log_set_level(AV_LOG_WARNING);
    avformat_network_init();
    status = avformat_open_input(&p.input, input, NULL, NULL);
    if (status < 0) { fail(&p, status, "cannot open input"); goto done; }
    status = avformat_find_stream_info(p.input, NULL);
    if (status < 0) { fail(&p, status, "cannot inspect input"); goto done; }
    p.video_in = av_find_best_stream(p.input, AVMEDIA_TYPE_VIDEO, -1, -1,
                                     &decoder_codec, 0);
    if (p.video_in < 0) { fail(&p, p.video_in, "input has no video stream"); goto done; }
    av_dict_set(&device_options, "primary_ctx", "1", 0);
    status = av_hwdevice_ctx_create(&p.device, AV_HWDEVICE_TYPE_CUDA, "0",
                                    device_options, 0);
    av_dict_free(&device_options);
    if (status < 0) { fail(&p, status, "cannot create CUDA device"); goto done; }
    p.decoder = avcodec_alloc_context3(decoder_codec);
    if (p.decoder == NULL) { fail(&p, AVERROR(ENOMEM), "cannot allocate decoder"); goto done; }
    status = avcodec_parameters_to_context(p.decoder,
                                           p.input->streams[p.video_in]->codecpar);
    if (status < 0) { fail(&p, status, "cannot configure decoder"); goto done; }
    p.decoder->hw_device_ctx = av_buffer_ref(p.device);
    p.decoder->get_format = cuda_format;
    status = avcodec_open2(p.decoder, decoder_codec, NULL);
    if (status < 0) { fail(&p, status, "cannot open NVDEC decoder"); goto done; }
    if (configure_output(&p, output, encoder) != 0) goto done;
    p.packet = av_packet_alloc();
    p.encoded = av_packet_alloc();
    p.decoded = av_frame_alloc();
    p.work = av_frame_alloc();
    if (p.packet == NULL || p.encoded == NULL || p.decoded == NULL || p.work == NULL) {
        fail(&p, AVERROR(ENOMEM), "cannot allocate media buffers");
        goto done;
    }
    while ((status = av_read_frame(p.input, p.packet)) >= 0) {
        int input_index = p.packet->stream_index;
        if (input_index == p.video_in) {
            status = avcodec_send_packet(p.decoder, p.packet);
            av_packet_unref(p.packet);
            if (status < 0) { fail(&p, status, "cannot submit packet to NVDEC"); goto done; }
            if (drain_decoder(&p, levels) != 0) goto done;
        } else if (input_index >= 0 && (unsigned)input_index < p.input->nb_streams &&
                   p.stream_map[input_index] >= 0) {
            AVStream *in_stream = p.input->streams[input_index];
            AVStream *out_stream = p.output->streams[p.stream_map[input_index]];
            av_packet_rescale_ts(p.packet, in_stream->time_base, out_stream->time_base);
            p.packet->stream_index = p.stream_map[input_index];
            p.packet->pos = -1;
            status = av_interleaved_write_frame(p.output, p.packet);
            av_packet_unref(p.packet);
            if (status < 0) { fail(&p, status, "cannot remux audio"); goto done; }
        } else {
            av_packet_unref(p.packet);
        }
    }
    if (status != AVERROR_EOF) { fail(&p, status, "cannot read input"); goto done; }
    status = avcodec_send_packet(p.decoder, NULL);
    if (status < 0) { fail(&p, status, "cannot flush NVDEC"); goto done; }
    if (drain_decoder(&p, levels) != 0) goto done;
    status = avcodec_send_frame(p.encoder, NULL);
    if (status < 0) { fail(&p, status, "cannot flush NVENC"); goto done; }
    if (drain_encoder(&p) != 0) goto done;
    status = av_write_trailer(p.output);
    if (status < 0) { fail(&p, status, "cannot finish output"); goto done; }
    status = 0;
    if (metrics != NULL) {
        metrics->frames = p.frame_count;
        metrics->seconds = (double)(av_gettime_relative() - started) / 1000000.0;
        metrics->width = p.decoder->width;
        metrics->height = p.decoder->height;
    }

done:
    pipeline_free(&p);
    return status < 0 || (error_size != 0 && error[0] != '\0') ? -1 : 0;
}
