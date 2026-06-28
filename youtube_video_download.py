import yt_dlp
import os

class YouTubeVideoURL:
    def __init__(self, url):
        self.url = url

    def download_youtube_video(self, output_path="testing"):
        try:
            os.makedirs(output_path, exist_ok=True)

            # -------- VIDEO --------
            print(f"\nDownloading VIDEO from: {self.url}")

            video_path = os.path.join(output_path, "video.mp4")

            video_opts = {
                'format': 'bestvideo[ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/best[ext=mp4]',
                'outtmpl': video_path,
                'noplaylist': True,
                'merge_output_format': 'mp4'
            }

            with yt_dlp.YoutubeDL(video_opts) as ydl:
                ydl.download([self.url])

            print("✅ Video download completed!")

            # -------- AUDIO --------
            print(f"\nDownloading AUDIO from: {self.url}")

            audio_path = os.path.join(output_path, "audio.wav")

            audio_opts = {
                'format': 'bestaudio/best',
                'outtmpl': os.path.join(output_path, "audio.%(ext)s"),
                'noplaylist': True,
                'postprocessors': [{
                    'key': 'FFmpegExtractAudio',
                    'preferredcodec': 'wav',
                    'preferredquality': '192',
                }],
            }

            with yt_dlp.YoutubeDL(audio_opts) as ydl:
                ydl.download([self.url])

            print("✅ Audio download completed!")

            # ✅ RETURN FIXED FILE PATHS
            return video_path, audio_path

        except yt_dlp.utils.DownloadError as de:
            print(f"\n❌ Download error: {str(de)}")
            return None, None

        except Exception as e:
            print(f"\n❌ Unexpected error: {str(e)}")
            return None, None